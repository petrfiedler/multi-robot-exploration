#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import socket
import pickle
import threading
import zlib

from messages import *
import Constants

MAX_UDP_PACKET_SIZE = Constants.CommunicationConst.MAX_UDP_PACKET_SIZE  # Maximum size for a UDP packet

class Communication:
    """
    Handles UDP broadcast communication between robots for map sharing.
    """
    def __init__(self, robot_id, callback_map, callback_pose=None, port=Constants.CommunicationConst.DEFAULT_PORT):
        """
        Initialize the communication module.
        
        Args:
            robot_id (int): Unique identifier for this robot
            callback_map (func): Function to call when a map is received from another robot
            callback_pose (func): Function to call when a pose is received from another robot
            port (int): UDP port to use for broadcasting
        """
        self.robot_id = robot_id
        self.callback_map = callback_map
        self.callback_pose = callback_pose
        self.port = port
        self.broadcast_ip = Constants.CommunicationConst.BROADCAST_IP
        
        # Setup UDP socket for broadcasting
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            self.sock.bind(('', self.port))
        except Exception as e:
            print(f"Communication bind failed: {e}")
            
        self.running = True
        # Start listening thread
        self.thread = threading.Thread(target=self.receive_loop)
        self.thread.daemon = True
        self.thread.start()
        
    def send_map(self, gridmap):
        """
        Broadcast the local map to other robots.
        Compresses the map data to fit within UDP packet limits.
        
        Args:
            gridmap (OccupancyGrid): The map to send
        """
        try:
            # Prepare packet with ID and Map
            data = ('map', self.robot_id, gridmap)
            serialized_data = pickle.dumps(data)
            
            # Compress data to avoid fragmentation issues with large maps
            compressed_data = zlib.compress(serialized_data)
            
            # Check if packet fits in standard UDP MTU
            if len(compressed_data) > MAX_UDP_PACKET_SIZE:
                print(f"Map too big to broadcast: {len(compressed_data)} bytes")
                return
                
            self.sock.sendto(compressed_data, (self.broadcast_ip, self.port))
        except Exception as e:
            print(f"Map send error: {e}")

    def send_pose(self, pose):
        """
        Broadcast the robot pose to other robots.
        
        Args:
            pose (Pose): The robot pose to send
        """
        try:
            # Prepare packet with ID and Pose
            data = ('pose', self.robot_id, pose)
            serialized_data = pickle.dumps(data)
            
            # Compress data
            compressed_data = zlib.compress(serialized_data)
            
            self.sock.sendto(compressed_data, (self.broadcast_ip, self.port))
        except Exception as e:
            print(f"Pose send error: {e}")
            
    def receive_loop(self):
        """
        Background loop to receive maps from other robots.
        Decompresses data and triggers the callback if the map is from a different robot.
        """
        print(f"Communication listening on port {self.port}")
        while self.running:
            try:
                # Receive UDP packet
                data, addr = self.sock.recvfrom(MAX_UDP_PACKET_SIZE)
                
                decompressed_data = zlib.decompress(data)
                message_type, sender_id, payload = pickle.loads(decompressed_data)
                
                # Only process messages from other robots
                if sender_id != self.robot_id:
                    if message_type == 'map':
                        self.callback_map(sender_id, payload)
                    elif message_type == 'pose' and self.callback_pose:
                        self.callback_pose(sender_id, payload)
                        
            except Exception:
                # Ignore malformed packets or errors during shutdown
                pass
                
    def stop(self):
        """
        Stop the communication thread and close the socket.
        """
        self.running = False
        try:
            self.sock.close()
        except:
            pass
