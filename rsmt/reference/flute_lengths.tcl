# Read one flattened pin list per line and report the native OpenROAD FLUTE tree.
if {[catch {
    set source [open $::env(RSMT_ORACLE_INPUT) r]
    while {[gets $source line] >= 0} {
        set xs {}
        set ys {}
        foreach {x y} $line {
            lappend xs $x
            lappend ys $y
        }
        stt::report_flute_tree $xs $ys 0
    }
    close $source
} message]} {
    puts stderr $message
    exit 1
}
