"""对外接口：当前全部未实现。"""


def prepare(items):
    raise NotImplementedError("prepare")


def process(batch, options=None):
    raise NotImplementedError("process")


def reset():
    raise NotImplementedError("reset")
