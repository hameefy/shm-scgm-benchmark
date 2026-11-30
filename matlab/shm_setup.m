function root = shm_setup()
%SHM_SETUP  Add the SHM-SCGM benchmark folders to the MATLAB path and pin the computation to one thread.
%   One thread: the counts must not depend on the order of summation in multithreaded vector operations,
%   and the wall times are comparable between runs.  Call once per session (and on every parallel worker).
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'shm'), fullfile(root, 'problems'), fullfile(root, 'problems', 'lvgen'), ...
    fullfile(root, 'problems', 'lvrt'), fullfile(root, 'run'), fullfile(root, 'analysis'), fullfile(root, 'tests'));
maxNumCompThreads(1);
end
