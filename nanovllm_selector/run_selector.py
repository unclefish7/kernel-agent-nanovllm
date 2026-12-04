"""已弃用的脚本入口，实现在 deprecated/mlp_selector/。"""

if __package__:
    from .deprecated.mlp_selector.run_selector import main
else:
    from deprecated.mlp_selector.run_selector import main


if __name__ == "__main__":
    raise SystemExit(main())
