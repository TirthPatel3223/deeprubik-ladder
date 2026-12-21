"""Q-and-V network for a masked rung (core/masked_davi.py: moves that are not always legal), for browser solving.

The masked counterpart of core/qrung.py, for the Curvy Copter Plus's shape rung. The network is the shape rung's
``PoseSetNet`` trunk (a sum of one vector per occupied pose) with 1 + T outputs: V(s) and, per move token t,
Q(s, t) = 1 + V(where t leads). A token that is blocked in s has no Q: it is masked out of the loss and of the search.

The search (``masked_q_beam``) is ``MaskedDavi.beam`` with the Q shortlist: one network pass per beam state gives
every legal token's Q, the best ``width * rerank`` (state, token) pairs make children, duplicates (set hash, so
look-alike pieces in either order are one state) and states seen before are dropped, V re-ranks them and the best
``width`` stay. Every move costs 1, so the first goal found is returned, as ``MaskedDavi.beam`` does.

Training distils the shape rung's value network (labels "teacher": V_T(s), Q_T(s, t) = 1 + V_T(child), 0 at a goal
child) on random legal walks from home and on the states the student's own searches visit from deep scrambles.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from core.masked_davi import MaskedDavi, PoseSetNet


class MaskedQNet(PoseSetNet):
    def __init__(self, n_poses: int, n_tokens: int, res_dim: int = 512, num_blocks: int = 4) -> None:
        super().__init__(n_poses, res_dim, num_blocks, True, 1.0)
        self.out = nn.Linear(res_dim, 1 + n_tokens)
        self.config = dict(n_poses=n_poses, n_tokens=n_tokens, res_dim=res_dim, num_blocks=num_blocks)
        self.n_tokens = n_tokens


@torch.no_grad()
def _eval(net: nn.Module, x: torch.Tensor, chunk: int = 1 << 15) -> torch.Tensor:
    was = net.training
    net.eval()
    out = []
    for s in range(0, x.shape[0], chunk):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out.append(net(x[s:s + chunk]).float())
    net.train(was)
    return torch.cat(out)


@dataclass
class MaskedQConfig:
    res_dim: int = 512
    num_blocks: int = 4
    batch_size: int = 8192
    lr: float = 1e-3
    lr_min: float = 0.05
    walkers: int = 4000
    walk_max: int = 80
    itrs_per_round: int = 200
    walk_pool: int = 2_000_000
    search_from: float = 3.0
    search_starts: int = 16
    search_proposals: int = 40_000
    search_width: int = 1000
    search_rerank: int = 4
    search_seconds: float = 6.0
    search_share: float = 0.5
    buffer_size: int = 1_000_000
    centred_weight: float = 1.0
    seed: int = 0


class MaskedQRung:
    def __init__(self, env, cfg: MaskedQConfig | None = None) -> None:
        self.env = env
        self.cfg = cfg or MaskedQConfig()
        self.device = env.device
        torch.manual_seed(self.cfg.seed)
        n_tok = env.resolve(env.home(1)).shape[1]
        self.net = MaskedQNet(env.n_poses, n_tok, self.cfg.res_dim, self.cfg.num_blocks).to(self.device)
        self.hash_table = torch.randint(-2 ** 62, 2 ** 62, (env.n_poses,),
                                        generator=torch.Generator().manual_seed(1234567)).to(self.device)
        self.history: list[dict] = []
        self.trained_seconds = 0.0
        self.steps = 0
        self.width, self.rerank = 1000, 4

    def hash_of(self, x: torch.Tensor) -> torch.Tensor:
        return self.hash_table[x.long()].sum(dim=-1)

    @torch.no_grad()
    def qv(self, states: torch.Tensor, moves: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """V (N,), Q (N, T) with blocked tokens at +inf."""
        out = _eval(self.net, states)
        v = out[:, 0].clamp(min=0)
        v = torch.where(self.env.is_goal(states), torch.zeros_like(v), v)
        moves = self.env.resolve(states) if moves is None else moves
        q = out[:, 1:].clamp(min=1.0)
        q = torch.where(moves >= 0, q, torch.full_like(q, float("inf")))
        return v, q

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({"kind": "masked_qrung/1", "net": self.net.state_dict(), "net_config": self.net.config,
                    "cfg": asdict(self.cfg), "history": self.history, "trained_seconds": self.trained_seconds,
                    "steps": self.steps, "width": self.width, "rerank": self.rerank}, tmp)
        tmp.replace(path)

    @staticmethod
    def from_checkpoint(env, path: str | Path) -> "MaskedQRung":
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        r = MaskedQRung(env, MaskedQConfig(**data["cfg"]))
        r.net.load_state_dict(data["net"])
        r.history, r.trained_seconds, r.steps = data["history"], data["trained_seconds"], data["steps"]
        r.width, r.rerank = data.get("width", 1000), data.get("rerank", 4)
        return r


@torch.no_grad()
def masked_q_beam(rung: MaskedQRung, start: torch.Tensor, width: int = 1000, max_steps: int = 150,
                  weight: float = 0.6, rerank: int = 4, deadline: float | None = None,
                  collect: list | None = None, stats: dict | None = None,
                  qv_fn: Callable | None = None) -> list[int] | None:
    """Moves (turn ids) from ``start`` to the goal, or None. ``qv_fn(states, moves)`` replaces ``rung.qv`` (ONNX)."""
    env = rung.env
    qv_fn = qv_fn or rung.qv
    s = start.reshape(1, -1).to(rung.device)
    if bool(env.is_goal(s)[0]):
        return []
    g = torch.zeros(1, device=rung.device)
    visited = rung.hash_of(s)
    parents: list[torch.Tensor] = []
    made: list[torch.Tensor] = []
    valued = 0

    def path(row: int, last: int) -> list[int]:
        out, r = [last], row
        for p, m in zip(reversed(parents), reversed(made)):
            out.append(int(m[r]))
            r = int(p[r])
        return out[::-1]

    for _ in range(max_steps):
        if deadline is not None and time.time() > deadline:
            break
        if collect is not None:
            collect.append(s)
        moves = env.resolve(s)                                              # (b, T)
        _v, q = qv_fn(s, moves)
        valued += s.shape[0]
        T = moves.shape[1]
        f = (weight * (g[:, None] + 1) + (q - 1)).reshape(-1)
        k = min(int(torch.isfinite(f).sum()), width * max(1, rerank) + width // 4)
        if k == 0:
            break
        sel = torch.topk(f, k, largest=False).indices
        rows = torch.div(sel, T, rounding_mode="floor")
        mv = moves.reshape(-1)[sel]
        kids = env.apply(s[rows], mv)
        goal = env.is_goal(kids)
        if bool(goal.any()):
            i = int(torch.nonzero(goal)[0])
            if stats is not None:
                stats["valued"] = stats.get("valued", 0) + valued
            return path(int(rows[i]), int(mv[i]))
        h = rung.hash_of(kids)
        order = torch.argsort(h, stable=True)                               # sel is in order of f: keep the first
        hs = h[order]
        first = torch.ones_like(hs, dtype=torch.bool)
        first[1:] = hs[1:] != hs[:-1]
        order, hs = order[first], hs[first]
        pos = torch.searchsorted(visited, hs).clamp_(max=visited.shape[0] - 1)
        order = order[visited[pos] != hs]
        if order.shape[0] == 0:
            break
        order = order.sort().values
        kids, rows, mv, fk = kids[order], rows[order], mv[order], f[sel][order]
        if rerank > 1 and kids.shape[0] > width:
            v, _q = qv_fn(kids, None)
            valued += kids.shape[0]
            score = weight * (g[rows] + 1) + v
        else:
            score = fk
        if score.shape[0] > width:
            t = torch.topk(score, width, largest=False).indices
            kids, rows, mv = kids[t], rows[t], mv[t]
        s, g = kids, g[rows] + 1
        parents.append(rows.cpu()); made.append(mv.cpu())
        visited = torch.sort(torch.cat([visited, rung.hash_of(s)]))[0]
    if stats is not None:
        stats["valued"] = stats.get("valued", 0) + valued
    return None


class MaskedQTrainer:
    def __init__(self, student: MaskedQRung, teacher: MaskedDavi, starts_fn: Callable[[int], torch.Tensor],
                 log: Callable[[str], None] | None = None) -> None:
        self.s, self.t = student, teacher
        self.env = student.env
        self.cfg = student.cfg
        self.starts_fn = starts_fn
        self.log = log or (lambda m: print(m, flush=True))
        self.opt = torch.optim.Adam(student.net.parameters(), lr=self.cfg.lr, fused=self.env.device.type == "cuda")
        self.pool: list[torch.Tensor] | None = None
        self.buf: list[torch.Tensor] | None = None
        self.rounds = 0

    @torch.no_grad()
    def label(self, states: torch.Tensor, chunk: int = 16384) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """V_T, Q_T (N, T) with 0 where blocked, and the legal mask."""
        env, t = self.env, self.t
        vs, qs, ms = [], [], []
        for a in range(0, states.shape[0], chunk):
            part = states[a:a + chunk]
            moves = env.resolve(part)
            legal = moves >= 0
            rows, toks = torch.nonzero(legal, as_tuple=True)
            kids = env.apply(part[rows], moves[rows, toks])
            kv = t.value(kids)                                     # 0 at the goal
            q = torch.zeros(moves.shape, device=env.device)
            q[rows, toks] = 1.0 + kv
            vs.append(t.value(part)); qs.append(q); ms.append(legal)
        return torch.cat(vs), torch.cat(qs), torch.cat(ms)

    @torch.no_grad()
    def search_round(self) -> dict:
        cfg = self.cfg
        starts = self.starts_fn(cfg.search_starts)
        visited, solved, lengths = [], 0, []
        for i in range(starts.shape[0]):
            col: list = []
            p = masked_q_beam(self.s, starts[i], width=cfg.search_width, rerank=cfg.search_rerank,
                              deadline=time.time() + cfg.search_seconds, collect=col)
            if col:
                visited.append(torch.cat(col))
            if p is not None:
                solved += 1
                lengths.append(len(p))
        if visited:
            x = torch.cat(visited)
            x = x[torch.randperm(x.shape[0], device=x.device)[:400_000]]
            v, q, m = self.label(x)
            self._add("buf", (x, v, q, m), cfg.buffer_size)
        return {"search_solved": solved / max(1, starts.shape[0]),
                "search_len": sum(lengths) / len(lengths) if lengths else float("nan"),
                "buffer": 0 if self.buf is None else int(self.buf[0].shape[0])}

    def _add(self, name: str, items, size: int) -> None:
        cur = getattr(self, name)
        if cur is None:
            setattr(self, name, list(items))
        else:
            setattr(self, name, [torch.cat([c, n])[-size:] for c, n in zip(cur, items)])

    def train(self, minutes: float, checkpoint: str | Path, pause_file: str | Path | None = None,
              eval_fn: Callable | None = None, eval_every: int = 10, save_minutes: float = 2.0) -> None:
        cfg, s = self.cfg, self.s
        t_start, base, last = time.time(), s.trained_seconds, time.time()
        total = 60.0 * minutes
        dev = self.env.device
        while s.trained_seconds - base < total:
            if pause_file is not None and Path(pause_file).exists():
                self.log("  pause file found: saving and stopping")
                break
            t0 = time.time()
            frac = min(1.0, (s.trained_seconds - base) / total)
            lr = cfg.lr * (cfg.lr_min + (1 - cfg.lr_min) * 0.5 * (1 + math.cos(math.pi * frac)))
            for gp in self.opt.param_groups:
                gp["lr"] = lr
            ws, _cost = self.t.walks(cfg.walkers, cfg.walk_max)
            ws = ws[torch.randperm(ws.shape[0], device=dev)[:max(1, ws.shape[0] // 2)]]
            self._add("pool", (ws, *self.label(ws)), cfg.walk_pool)
            stats = {}
            if (s.trained_seconds - base) / 60.0 >= cfg.search_from and cfg.search_starts > 0:
                stats = self.search_round()
            t_data = time.time() - t0
            s.net.train()
            P = self.pool[0].shape[0]
            n_buf = int(cfg.batch_size * cfg.search_share) if self.buf is not None and self.buf[0].shape[0] >= cfg.batch_size else 0
            acc = torch.zeros(3, device=dev)
            for _ in range(cfg.itrs_per_round):
                i = torch.randint(0, P, (cfg.batch_size - n_buf,), device=dev)
                xb, vb, qb, mb = (t[i] for t in self.pool)
                if n_buf:
                    j = torch.randint(0, self.buf[0].shape[0], (n_buf,), device=dev)
                    xb, vb, qb, mb = (torch.cat([a, b[j]]) for a, b in zip((xb, vb, qb, mb), self.buf))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = s.net(xb)
                out = out.float()
                pv, pq = out[:, 0], out[:, 1:]
                mf = mb.float()
                nl = mf.sum(1).clamp(min=1)
                lv = ((pv - vb) ** 2).mean()
                lq = (((pq - qb) ** 2) * mf).sum() / mf.sum().clamp(min=1)
                cp = pq - ((pq * mf).sum(1) / nl)[:, None]
                ct = qb - ((qb * mf).sum(1) / nl)[:, None]
                lc = (((cp - ct) ** 2) * mf).sum() / mf.sum().clamp(min=1)
                loss = lv + lq + cfg.centred_weight * lc
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                acc += torch.stack([lv.detach(), lq.detach(), lc.detach()])
                s.steps += 1
            self.rounds += 1
            s.trained_seconds = base + (time.time() - t_start)
            ls = (acc / cfg.itrs_per_round).tolist()
            row = {"round": self.rounds, "minutes": round(s.trained_seconds / 60, 2), "lr": lr, "loss_v": ls[0],
                   "loss_q": ls[1], "loss_c": ls[2], "pool": P, "data_s": round(t_data, 1),
                   "round_s": round(time.time() - t0, 1), **stats}
            if eval_fn is not None and self.rounds % eval_every == 0:
                row.update(eval_fn(s))
            s.history.append(row)
            extra = "".join(f"  {k} {v:.3g}" if isinstance(v, float) else f"  {k} {v}" for k, v in row.items()
                            if k not in ("round", "minutes", "lr", "loss_v", "loss_q", "loss_c"))
            self.log(f"  round {self.rounds:4d}  {row['minutes']:6.1f} min  lr {lr:.2e}  loss V {ls[0]:.4f} Q {ls[1]:.4f}"
                     f" centred {ls[2]:.4f}{extra}")
            if time.time() - last > 60 * save_minutes:
                s.save(checkpoint)
                last = time.time()
        s.save(checkpoint)
