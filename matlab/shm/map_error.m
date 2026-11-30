function [status, msg] = map_error(ME)
%MAP_ERROR  Map an error raised inside a solver to a run status (as the Python except clauses do).  Any other
%error is an implementation error and is rethrown (the controller records it as 'implementation_error').
switch ME.identifier
    case 'shm:budget'
        status = 'max_function_evaluations'; msg = ME.message;
    case 'shm:nonfinite'
        status = 'numerical_error'; msg = ME.message;
    case 'shm:overflow'
        status = 'numerical_error'; msg = ME.message;
    otherwise
        rethrow(ME);
end
end
