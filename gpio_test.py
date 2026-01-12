import gpiod
from gpiod.line import Direction, Value

chip = gpiod.Chip("/dev/gpiochip1")
cfg  = gpiod.LineSettings(direction=Direction.OUTPUT)
req  = chip.request_lines(consumer="my-in", config={8: cfg})
print(req.set_value(8,Value.INACTIVE))
#req.release(); 
#chip.close()