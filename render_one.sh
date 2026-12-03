#!/bin/bash
# Render one film at 720p: bash render_one.sh 3|4|5|6   (resumable; rerun after a restart)
set -e; cd "$(dirname "$0")"; N=$1
[ -x .venv/bin/python ] || { python3.11 -m venv .venv || python3 -m venv .venv; .venv/bin/pip install -q bpy==4.5.17; }
case $N in
3) F=film3.py; SH=shots3; OUT=3_undercover_on_ice_720p
   L=("cold_open,title,drop_in,igloo_hq,gear_up,journey,campus_wide,klaus_office,factory_floor" "clue,snowmobile,glacier_approach,snowman,ice_slide,bear_base,eavesdrop,chase_base,mine_cart,borer_launch" "raid_begins,elf_defence,vault_fight,sleigh_launch,sleigh_duel,tree_lighting,truce,medals,stinger,credits");;
4) F=film4.py; SH=shots4; OUT=4_not_so_secret_service_720p
   L=("cold_open,title,meet,incognito,sweep,speech,kidnap,getaway" "pursuit,in_flight,road_north,bread_bombs,border,forest,sneak" "lair,showdown,missile,homecoming,medals,stinger,credits");;
5) F=film5.py; SH=shots5; OUT=5_the_paella_protocol_720p
   L=("cold_open,title,tapas,briefing,stakeout,market,fiesta" "heist,bull_run,road,roadblock,windmills,picnic,hideout" "ambush,pursuit,balloon,return,medals,stinger,credits");;
6) F=film6.py; SH=shots6; OUT=6_enter_the_dragon_kite_720p
   L=("cold_open,title,great_wall,training,dumpling,workshop,night_market" "rooftops,bamboo,river,ascent,ambush,temple,showdown" "eclipse,kite,moon,capture,medals,stinger,credits");;
esac
mkdir -p out
PY=$PWD/.venv/bin/python SIZE=1280x720 bash scripts/render_film.sh $F $PWD/frames$N audio/soundtrack${N}_voiced.wav out/$OUT.mp4 $SH "${L[@]}"
cd out && split -b 90m -d $OUT.mp4 $OUT.mp4.part && echo RENDERED $N
