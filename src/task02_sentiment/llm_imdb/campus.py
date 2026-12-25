"""Opt-in Windows per-socket campus route; never change global DNS or routes."""
import http.client
import json
import os
import socket
import ssl
import struct


class CampusHTTPS(http.client.HTTPSConnection):
    def connect(self):
        # Windows IP_UNICAST_IF expects a network-byte-order interface index.
        with_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with_socket.settimeout(self.timeout)
            index = int(os.environ['TONGJI_WIFI_INDEX'])
            with_socket.setsockopt(socket.IPPROTO_IP, 31, struct.pack('!I', index))
            with_socket.connect((os.environ['TONGJI_CAMPUS_IPV4'], 443))
            self.sock = ssl.create_default_context().wrap_socket(
                with_socket, server_hostname=self.host)
        except BaseException:
            with_socket.close()
            raise


def send_on_wifi(body, timeout):
    conn = CampusHTTPS('agi.tongji.edu.cn', timeout=timeout)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(body).encode(),
                     {'Content-Type': 'application/json',
                      'Authorization': 'Bearer ' + os.environ['TONGJI_API_KEY']})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()
