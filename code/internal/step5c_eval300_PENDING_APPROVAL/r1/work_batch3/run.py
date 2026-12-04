import lib
for f in ['c1.py','c2.py','c3.py','c4.py']: exec(open(f).read())
lib.write()
