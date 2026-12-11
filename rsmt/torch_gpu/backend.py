from rsmt.common.torch_flute import bind_flute


def make_runner(table, tensors):
    return bind_flute(table, tensors)
