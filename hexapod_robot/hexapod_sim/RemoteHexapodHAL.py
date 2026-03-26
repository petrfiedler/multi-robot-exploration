import socket
import pickle
import struct
import numpy as np
import time
import sys

try:
    from messages import *
except:
    pass

class RemoteHexapodHAL:
    """ Class for interfacing with the simulator wrapper remotely
    """
    def __init__(self, robot_id, simulation_step=1, host='localhost', port=9999):
        """ Constructor
        Args:
            robot_id: int - ID of the robot
            simulation_step: int - simulation step size
            host: str - hostname of the wrapper
            port: int - port of the wrapper
        """
        self.robot_id = robot_id
        self.host = host
        self.port = port
        self.socket = None
        self.connect()

    def connect(self):
        """ Establish connection to the Simulator Wrapper
        """
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.host, self.port))
            
            # Send robot ID
            self.socket.send(str(self.robot_id).encode('utf-8'))
            
            # Wait for acknowledgement
            self.socket.recv(1024)
            print(f"Connected to Simulator Wrapper for Robot {self.robot_id}")
            
        except Exception as e:
            print(f"Could not connect to Simulator Wrapper: {e}")
            sys.exit(1)

    def _send_command(self, cmd):
        """ Send a command to the wrapper and wait for response
        Args:
            cmd: dict - command to send
        Returns:
            dict: response from the wrapper
        """
        try:
            data = pickle.dumps(cmd)
            # Send length + data
            self.socket.send(len(data).to_bytes(4, 'big') + data)
            
            # Receive length
            length_bytes = b''
            while len(length_bytes) < 4:
                chunk = self.socket.recv(4 - len(length_bytes))
                if not chunk: break
                length_bytes += chunk
            
            if len(length_bytes) < 4: raise Exception("Connection closed")
            length = int.from_bytes(length_bytes, 'big')
            
            # Receive data
            response_data = b''
            while len(response_data) < length:
                response_data += self.socket.recv(length - len(response_data))
                
            return pickle.loads(response_data)
        except Exception as e:
            print(f"Communication error: {e}")
            sys.exit(1)

    def set_all_servo_position(self, angles):
        """ Set position of all servos
        Args:
            angles: list - angles for all servos
        """
        self._send_command({'type': 'set_servos', 'angles': angles})

    def get_all_servo_position(self):
        """ Get position of all servos
        Returns:
            list: angles of all servos
        """
        resp = self._send_command({'type': 'get_servos'})
        return resp.get('angles')

    def get_robot_odometry(self):
        """ Get robot odometry
        Returns:
            Odometry: robot odometry
        """
        resp = self._send_command({'type': 'get_odometry'})
        return resp.get('odometry')

    def get_robot_collision(self):
        """ Get robot collision state
        Returns:
            bool: True if collision detected
        """
        resp = self._send_command({'type': 'get_collision'})
        return resp.get('collision')

    def get_laser_scan(self):
        """ Get laser scan data
        Returns:
            LaserScan: laser scan data
        """
        resp = self._send_command({'type': 'get_laser'})
        return resp.get('scan')

    def stop_simulation(self):
        """ Stop the simulation
        """
        self._send_command({'type': 'stop_sim'})

    def disconnect_simulator(self):
        """ Disconnect from the simulator
        """
        if self.socket:
            self.socket.close()
