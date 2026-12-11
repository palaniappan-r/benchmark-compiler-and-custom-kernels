# Read a placed OpenDB checkpoint and export eligible net coordinates in DBU.
if {[catch {
    read_db $::env(RSMT_ODB)
    set block [ord::get_db_block]
    set out [open $::env(RSMT_PIN_EXPORT) w]
    fconfigure $out -encoding utf-8
    puts $out [join [list [$block getName] [$block getDbUnitsPerMicron]] "\t"]

    set rows {}
    set counts [dict create supply 0 unplaced_or_missing 0 below_degree 0 above_degree 0]
    foreach net [$block getNets] {
        if {[$net getSigType] in {POWER GROUND}} {
            dict incr counts supply
            continue
        }
        set pins {}
        set complete 1
        foreach term [$net getITerms] {
            if {![[$term getInst] isPlaced]} {
                set complete 0
                break
            }
            lassign [$term getAvgXY] found x y
            if {!$found} {
                set complete 0
                break
            }
            dict set pins [list $x $y] 1
        }
        if {$complete} {
            foreach term [$net getBTerms] {
                lassign [$term getFirstPinLocation] found x y
                if {!$found} {
                    set complete 0
                    break
                }
                dict set pins [list $x $y] 1
            }
        }
        if {!$complete} {
            dict incr counts unplaced_or_missing
            continue
        }
        set degree [dict size $pins]
        if {$degree < 4} {
            dict incr counts below_degree
        } elseif {$degree > 9} {
            dict incr counts above_degree
        } else {
            set name [$net getName]
            if {[regexp {[\t\r\n]} $name]} {
                error "Net names cannot contain tabs or newlines."
            }
            lappend rows [list $name {*}[concat {*}[dict keys $pins]]]
        }
    }

    puts $out [join $counts "\t"]
    foreach row [lsort -index 0 -ascii $rows] {
        puts $out [join $row "\t"]
    }
    close $out
} message]} {
    puts stderr $message
    exit 1
}
