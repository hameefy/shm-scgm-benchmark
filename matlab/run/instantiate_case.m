function [P, x0] = instantiate_case(c, data_dir)
%INSTANTIATE_CASE  Problem and starting point of one exported case (port of suite.instantiate).
%   lv06, lv19: built from the generated routines (problems/lvgen); cz, sp: built from the instance file exported by
%   tools/export_for_matlab.py (data_dir/instances/<file>.mat), which holds the data and the starting point, so that
%   no image is read and nothing random is regenerated in MATLAB.
switch c.family
    case 'lv06'
        [P, x0] = lv06_problem(c.spec.nx);
    case 'lv19'
        [P, x0] = lv19_problem(c.spec.nx);
    case {'cz', 'sp'}
        S = load(fullfile(data_dir, 'instances', c.instance));
        if ~strcmp(strtrim(S.case_id), c.case_id)
            error('shm:data', 'instance file %s belongs to %s, not %s', c.instance, strtrim(S.case_id), c.case_id);
        end
        if strcmp(c.family, 'cz'), P = cz_problem(S); else, P = sp_problem(S); end
        x0 = S.x0(:);
    otherwise
        error('shm:data', 'unknown family %s', c.family);
end
end
