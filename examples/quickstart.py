from bitloom_cli import demo

report = demo()
for stage in report["stages"]:
    print(stage["bits"], stage["delta_bytes"], stage["repeat_bytes"])
    assert stage["repeat_bytes"] == 0
