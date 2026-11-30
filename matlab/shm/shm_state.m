function S = shm_state(x, mu)
%SHM_STATE  Initial state of the main loop of shm_run (fields used by shm_pass).
S = struct('x', x, 'mu', mu, 'f', [], 'g', [], 'start', true, 'gprev', [], 'dprev', [], 'y', [], 's_prev', [], ...
    'a_prev', [], 'gd_prev', [], 'df_prev', [], 'k', 0, 'status', 'max_iterations', 'msg', '', 'L', new_log());
end
