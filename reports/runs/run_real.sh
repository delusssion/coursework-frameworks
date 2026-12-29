P=.venv/bin/python
for v in R R+H; do for s in main small; do $P -m src.train --task text --variant $v --series $s; done; done
for s in main small; do for v in R R+H; do $P -m src.train --task image --variant $v --series $s; done; done
