from rsmt.common.torch_flute import bind_flute


def make_runner(table):
    return bind_flute(table, table.to_tensors("cpu"))
