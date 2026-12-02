import runner_io_main, inspect
print(runner_io_main.__file__)
print([n for n in dir(runner_io_main) if not n.startswith('_')])
print(inspect.getsource(runner_io_main))