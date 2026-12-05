# Starting point

The shared repository was clean at commit `bb79bfcc8f0984795e2efff39945c387acb80291`.
`SOURCE.sha256` lists the exact copied Python modules and tests from
`/srv/project/ddm-milestone-3`. The private Milestone 3 snapshot has an empty
Git metadata directory. Its DDM, MLE, EZ and mixture modules match the shared
copies. Shared benchmark additions include 200/250 ms trimming and free drift
(fitting duplicated condition tables independently). This milestone uses the
existing 250 ms trim and retains shared drift. Source configurations,
checkpoints and empirical inputs remain in their original workspaces. Exact copies of
the shared configurations and Dutilh CSV support the unmodified legacy tests.
