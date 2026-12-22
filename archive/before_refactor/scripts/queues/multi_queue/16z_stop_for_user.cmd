rem Stop the queue here, after the two pilot runs and the 5x5x5 design dry run; the Tangram re-run (17) waits for the user.
python -c "open('data/universal/queue_multi/STOP', 'w').close(); print('queue stopped for the user')"
