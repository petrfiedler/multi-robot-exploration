import socket
import threading
import pickle
import sys
import os

# Add the current directory to sys.path to allow imports
sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'hexapod_robot'))

from hexapod_sim import HexapodHAL
from messages import *
import Constants

# Global lock for V-REP connection initialization
# vrep_connect_lock = threading.Lock()

import hexapod_sim.vrep_api.vrep as vrep

class SimulatorWrapper:
    """ Class to handle multiple robot connections to a single V-REP instance
    """
    def __init__(self, host=Constants.SimulatorConst.DEFAULT_HOST, port=Constants.SimulatorConst.DEFAULT_PORT):
        """ Constructor
        Args:
            host: str - hostname to bind to
            port: int - port to listen on
        """
        self.host = host
        self.port = port
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(5)
        print(f"Simulator Wrapper listening on {self.host}:{self.port}")
        
        self.clients = []
        self.running = True
        
        # Connect to V-REP once
        self.clientID = self.connect_vrep()

    def connect_vrep(self):
        """ Establish connection to the V-REP simulator
        Returns:
            int: clientID of the V-REP connection
        """
        print("Connecting to V-REP...")
        vrep.simxFinish(-1) 
        IP_address = Constants.SimulatorConst.VREP_IP
        port = Constants.SimulatorConst.VREP_PORT
        waitUntilConnected = True
        doNotReconnectOnceDisconnected = True
        timeOutInMs = Constants.SimulatorConst.VREP_TIMEOUT_MS
        commThreadCycleInMs = Constants.SimulatorConst.VREP_COMM_CYCLE_MS
        clientID = vrep.simxStart(IP_address, port, waitUntilConnected, doNotReconnectOnceDisconnected, timeOutInMs, commThreadCycleInMs)
        if clientID != -1:
            print("Connected to V-REP remote API server")
        else:
            print("Connection to V-REP remote API server failed")
            sys.exit(1)
        return clientID

    def start(self):
        """ Start the server loop
        """
        try:
            while self.running:
                client_sock, address = self.server_socket.accept()
                print(f"Accepted connection from {address}")
                client_thread = threading.Thread(target=self.handle_client, args=(client_sock,))
                client_thread.daemon = True
                client_thread.start()
                self.clients.append(client_thread)
        except KeyboardInterrupt:
            print("Stopping Wrapper...")
        finally:
            self.server_socket.close()
            if self.clientID != -1:
                vrep.simxFinish(self.clientID)

    def handle_client(self, conn):
        """ Handle individual client connection
        Args:
            conn: socket object for the client
        """
        hal = None
        try:
            # Handshake: Receive Robot ID
            data = conn.recv(Constants.SimulatorConst.RECV_BUFFER_SIZE)
            if not data: return
            
            # Parse robot ID
            robot_id = int(data.decode('utf-8'))
            print(f"Client identified as Robot {robot_id}")

            # Initialize HAL for this robot using shared clientID
            hal = HexapodHAL.HexapodHAL(robot_id, Constants.SimulatorConst.SIMULATION_STEP, clientID=self.clientID) 
            
            # Send acknowledgement
            conn.send(b'ok')

            while True:
                # Receive command length
                length_bytes = b''
                while len(length_bytes) < Constants.SimulatorConst.HEADER_SIZE:
                    chunk = conn.recv(Constants.SimulatorConst.HEADER_SIZE - len(length_bytes))
                    if not chunk: break
                    length_bytes += chunk
                
                if len(length_bytes) < Constants.SimulatorConst.HEADER_SIZE: break
                length = int.from_bytes(length_bytes, 'big')
                
                # Receive command data
                data = b''
                while len(data) < length:
                    data += conn.recv(length - len(data))
                
                cmd = pickle.loads(data)
                
                # Process command
                response = {}
                if cmd['type'] == 'set_servos':
                    hal.set_all_servo_position(cmd['angles'])
                    response = {'status': 'ok'}
                elif cmd['type'] == 'get_servos':
                    response = {'angles': hal.get_all_servo_position()}
                elif cmd['type'] == 'get_odometry':
                    response = {'odometry': hal.get_robot_odometry()}
                elif cmd['type'] == 'get_collision':
                    response = {'collision': hal.get_robot_collision()}
                elif cmd['type'] == 'get_laser':
                    response = {'scan': hal.get_laser_scan()}
                elif cmd['type'] == 'stop_sim':
                    hal.stop_simulation()
                    response = {'status': 'stopped'}
                
                # Send response
                out = pickle.dumps(response)
                conn.send(len(out).to_bytes(Constants.SimulatorConst.HEADER_SIZE, 'big') + out)

        except Exception as e:
            print(f"Error handling client: {e}")
        finally:
            if hal:
                hal.disconnect_simulator()
            conn.close()
            print("Client disconnected")

if __name__ == "__main__":
    wrapper = SimulatorWrapper()
    wrapper.start()
