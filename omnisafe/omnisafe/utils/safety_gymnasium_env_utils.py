def change_hazards(base_env, n_hazards):

    assert base_env is not None, 'base_env is None'
    assert hasattr(base_env, 'task'), 'base_env does not have the field `task`'
    assert hasattr(base_env.task, 'hazards'), 'base_env.task does not have the field `hazards`'

    base_env.task.hazards.num = n_hazards
    base_env.task.placements_conf.placements = None
    base_env.task._build()
