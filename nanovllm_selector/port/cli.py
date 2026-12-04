"""已弃用的图驱动生成入口，保留原命令。"""

from ..deprecated.graph_port.cli import build_parser, main


if __name__ == "__main__":
    raise SystemExit(main())
