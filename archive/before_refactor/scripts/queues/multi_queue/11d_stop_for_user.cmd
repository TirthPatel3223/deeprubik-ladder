rem Stop the queue here: the 5x5x5 specialist (paused) and the pilots wait for the user's decision after the retraining.
python -c "open('data/universal/queue_multi/STOP', 'w').close(); print('queue stopped for the user')"
