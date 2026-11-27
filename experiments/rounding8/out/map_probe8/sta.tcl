read_liberty /home/work/DSE/prefix_fronts/artifacts/wd_liberty/nangate45_fa.lib
read_verilog /home/work/DSE/fronts/experiments/rounding8/out/map_probe8/mapped.v
link_design mult
report_checks -unconstrained -path_delay max -digits 4
exit
