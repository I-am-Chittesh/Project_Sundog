# this is the mission status logger the undergiven are all the popssible states'
# if it shows anything else...........jus hope it doesn't
# sundog_sim (laptop visual panel highlights) and sundog_bridge (operator logs).
#
# state:  IDLE | OUTBOUND | SERVICING | RETURN_HOME | REACHED | FAILED
# reason: ok | collision | tipped | stuck | timeout | no_path | invalid_panel
int32 panel_id
string state
string reason
float32 dist_to_goal
float32 infer_ms