#!/usr/bin/env python3
"""Minimal CLI for the UR5 program executor services."""

import argparse
import sys
from typing import Callable

import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from std_srvs.srv import SetBool, Trigger


class ProgramCLI(Node):
    def __init__(self) -> None:
        super().__init__("ur5_program_cli")
        self._set_params = self.create_client(SetParameters, "/ur5_program_executor/set_parameters")
        self._load = self.create_client(Trigger, "/ur5_program_executor/load_program")
        self._execute = self.create_client(Trigger, "/ur5_program_executor/execute_program")
        self._list = self.create_client(Trigger, "/ur5_program_executor/list_programs")
        self._stop = self.create_client(Trigger, "/ur5_program_executor/stop")
        self._pause = self.create_client(SetBool, "/ur5_program_executor/pause")

    def _call(self, client, request, *, timeout_sec: float = 5.0):
        if not client.wait_for_service(timeout_sec=timeout_sec):
            raise RuntimeError(f"Service unavailable: {client.srv_name}")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_sec)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"Service call timed out: {client.srv_name}")
        return future.result()

    def set_program_file(self, path: str) -> None:
        req = SetParameters.Request()
        req.parameters = [
            Parameter(
                name="program_file",
                value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=path),
            )
        ]
        result = self._call(self._set_params, req)
        if not result.results or not result.results[0].successful:
            reason = result.results[0].reason if result.results else "unknown failure"
            raise RuntimeError(f"Failed to set program_file: {reason}")

    def do_trigger(self, client) -> str:
        res = self._call(client, Trigger.Request())
        if not res.success:
            raise RuntimeError(res.message)
        return res.message

    def do_pause(self, pause: bool) -> str:
        req = SetBool.Request()
        req.data = pause
        res = self._call(self._pause, req)
        if not res.success:
            raise RuntimeError(res.message)
        return res.message


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI for ur5_program_executor")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available .prog files")
    load = sub.add_parser("load", help="Set program_file and load it")
    load.add_argument("program_file")
    execute = sub.add_parser("execute", help="Set program_file if provided and execute")
    execute.add_argument("program_file", nargs="?")
    sub.add_parser("stop", help="Stop the current execution")
    pause = sub.add_parser("pause", help="Pause or resume execution")
    pause.add_argument("state", choices=["on", "off"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rclpy.init(args=None)
    node = ProgramCLI()
    try:
        if args.command == "list":
            print(node.do_trigger(node._list))
        elif args.command == "load":
            node.set_program_file(args.program_file)
            print(node.do_trigger(node._load))
        elif args.command == "execute":
            if args.program_file:
                node.set_program_file(args.program_file)
                print(node.do_trigger(node._load))
            print(node.do_trigger(node._execute))
        elif args.command == "stop":
            print(node.do_trigger(node._stop))
        elif args.command == "pause":
            print(node.do_pause(args.state == "on"))
        else:
            raise RuntimeError(f"Unknown command: {args.command}")
        return 0
    except Exception as exc:
        print(f"program_cli error: {exc}", file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
