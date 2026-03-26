#!/bin/bash

# Start the Simulator Wrapper
echo "Starting Simulator Wrapper..."
python3 Explorer.py wrapper &
WRAPPER_PID=$!
echo "PID of Wrapper: $WRAPPER_PID"

sleep 2

# Start Robot 0
echo "Starting Robot 0..."
python3 Explorer.py robot 0 &
ROBOT0_PID=$!
echo "PID of Robot 0: $ROBOT0_PID"

sleep 5

# Start Robot 1
echo "Starting Robot 1..."
python3 Explorer.py robot 1 &
ROBOT1_PID=$!
echo "PID of Robot 1: $ROBOT1_PID"

echo "System running. Press Enter to stop."
read

kill $ROBOT0_PID
kill $ROBOT1_PID
kill $WRAPPER_PID
