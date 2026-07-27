"""
MT5 connection management.

Handles connecting to and disconnecting from the MetaTrader 5 terminal.
Credentials are loaded from environment variables (see .env).
"""

import os
from dotenv import load_dotenv
import MetaTrader5 as mt5


load_dotenv()


class MT5Connection:
    """Manages a connection to the MetaTrader 5 terminal.

    Use as a context manager to ensure cleanup:
        with MT5Connection() as conn:
            # do stuff with MT5
    """

    def __init__(self):
        self.login = int(os.getenv("MT5_LOGIN", "0"))
        self.password = os.getenv("MT5_PASSWORD", "")
        self.server = os.getenv("MT5_SERVER", "")
        self.path = os.getenv("MT5_PATH", "")
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """Whether the MT5 terminal is currently connected."""
        return self._connected

    def connect(self) -> bool:
        """Initialize MT5 terminal and log in. Returns True on success."""
        init_kwargs = {}
        if self.path:
            init_kwargs["path"] = self.path

        if not mt5.initialize(**init_kwargs):
            print(f"MT5 initialize failed: {mt5.last_error()}")
            return False

        if not mt5.login(self.login, password=self.password, server=self.server):
            print(f"MT5 login failed: {mt5.last_error()}")
            mt5.shutdown()
            return False

        self._connected = True
        account = mt5.account_info()
        print(f"Connected to {account.server}")
        print(f"Account: {account.login} ({account.name})")
        print(f"Balance: {account.balance} {account.currency}")
        return True

    def disconnect(self):
        """Shut down the MT5 connection."""
        if self._connected:
            mt5.shutdown()
            self._connected = False
            print("MT5 disconnected.")

    def __enter__(self):
        if not self.connect():
            raise ConnectionError("Failed to connect to MT5")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False
