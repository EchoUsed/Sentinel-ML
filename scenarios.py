import socket
import random


class Scenarios:
    def __init__(self, directory, seed):
        self.directory = directory
        self.rng = random.Random(seed)
        self.file_id = 0
        self.connections = 0
        self.servers = []

    def __enter__(self):
        for _ in range(3):
            server = socket.socket(
                socket.AF_INET,
                socket.SOCK_STREAM
            )
            server.bind(("127.0.0.1", 0))
            server.listen(5)
            server.settimeout(1)
            self.servers.append(server)

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for server in self.servers:
            server.close()

    def create_files(self, count):
        for _ in range(count):
            self.file_id += 1

            path = self.directory / f"file_{self.file_id}.txt"
            path.write_bytes(b"A" * 1024)

            if self.rng.random() < 0.3:
                path.read_bytes()

    def local_connection(self):
        server = self.rng.choice(self.servers)
        address = server.getsockname()

        with socket.create_connection(
            address, timeout=1
        ) as client:

            connection, _ = server.accept()

            with connection:
                connection.settimeout(1)
                client.sendall(b"test")
                connection.recv(4)

        self.connections += 1

    def run(self, scenario):
        if scenario == "normal":
            self.create_files(self.rng.randint(0, 3))

            if self.rng.random() < 0.4:
                self.local_connection()

        elif scenario == "file_burst":
            self.create_files(self.rng.randint(40, 70))

        elif scenario == "network_scan":
            for _ in range(self.rng.randint(20, 35)):
                self.local_connection()

        elif scenario == "modified_burst":
            self.create_files(self.rng.randint(3, 5))

        else:
            raise ValueError("Scenario inconnu")
