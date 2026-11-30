function row = run_pair(c, sdef, protocol, preset, data_dir)
%RUN_PAIR  Run one (case, solver) pair and return its CSV row (port of controller.run_pair).  Never throws: an
%error that is not a run status becomes a row with status implementation_error and the message.
%   Timing: runs shorter than protocol.timing_short seconds are repeated (deterministically) up to
%   protocol.timing_repeats calls; the median wall and CPU times are reported, and timing_consistent is false if a
%   rerun gives different counts or status.
row = struct('key', sprintf('%s||%s', c.case_id, sdef.name), 'preset', preset, 'family', c.family, ...
    'case_id', c.case_id, 'solver', sdef.name, 'eps_mu', protocol.eps_mu, 'eps_g', protocol.eps_g, ...
    'maxit', protocol.maxit, 'max_nf', protocol.max_nf, 'timestamp', char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')));
try
    [P, x0] = instantiate_case(c, data_dir);
    row.problem = P.name;
    row.n = numel(x0);
    opts = sdef.opts;
    if isempty(opts), opts = struct(); end
    opts.eps_mu = protocol.eps_mu; opts.eps_g = protocol.eps_g; opts.maxit = protocol.maxit;
    opts.max_nf = protocol.max_nf; opts.max_ng = protocol.max_ng;
    R = run_solver(sdef.fn, P, x0, opts);
    walls = R.time_wall; cpus = R.time_cpu; consistent = true;
    reps = 1;
    if isfield(protocol, 'timing_repeats'), reps = protocol.timing_repeats; end
    if reps > 1 && R.time_wall < protocol.timing_short
        for r = 2:reps                                   % deterministic reruns, for the timing only
            R2 = run_solver(sdef.fn, P, x0, opts);
            walls(end + 1) = R2.time_wall; cpus(end + 1) = R2.time_cpu; %#ok<AGROW>
            consistent = consistent && isequal([R2.iterations, R2.nf, R2.ng], [R.iterations, R.nf, R.ng]) && ...
                strcmp(R2.status, R.status);
        end
    end
    keys = {'status', 'success', 'exit', 'iterations', 'nf', 'ng', 'invalid_f', 'ls_trials', 'restarts', ...
        'spectral', 'thr_reductions', 'safeguard_reductions', 'mu_final', 'gnorm_final', 'f_final', ...
        'descent_fallbacks', 'min_cos', 'a0_clipped', 'diag'};
    for i = 1:numel(keys), row.(keys{i}) = R.(keys{i}); end
    row.time_wall = median(walls); row.time_cpu = median(cpus);
    row.timing_runs = numel(walls); row.timing_consistent = consistent;
    row.message = R.message;
    if isfield(P, 'psnr'), row.psnr = P.psnr(R.x); end
catch ME
    row.status = 'implementation_error'; row.success = false;
    msg = sprintf('%s: %s', ME.identifier, ME.message);
    if ~isempty(ME.stack)
        msg = sprintf('%s | %s line %d', msg, ME.stack(1).name, ME.stack(1).line);
    end
    row.message = msg(1:min(end, 400));
end
end
