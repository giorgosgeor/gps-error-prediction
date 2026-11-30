# config.py - settings for the stationary GPS logger (MicroPython)
# Board: LilyGO T-Beam Supreme (ESP32-S3). Pin numbers are from the course slides.

# GPS (Quectel L76K) on a serial port
GPS_UART_ID = 1
GPS_RX_PIN = 9         # ESP32 receives the GPS data on IO9 ("GPS_RX_PIN IO09")
GPS_TX_PIN = 8         # ESP32 sends to the GPS on IO8 ("GPS_TX_PIN IO08")
GPS_WAKEUP_PIN = 7     # held high so the L76K stays awake (None = leave it alone)

# Weather sensor (BME280): switched off, the models don't use weather.
BME_ENABLE = False

# BME280, OLED screen and magnetometer share this I2C bus
I2C_ID = 0
I2C_SDA_PIN = 17
I2C_SCL_PIN = 18
I2C_FREQ = 400000       # same speed as the course's screen example

# Power chip (AXP2101) on its own I2C bus. It switches the GPS and sensors on.
PMU_ENABLE = True
PMU_I2C_ID = 1
PMU_SDA_PIN = 42
PMU_SCL_PIN = 41

# Motion sensor (QMI8658) on SPI. The SD card slot shares this bus.
# Switched off: the project doesn't use it.
IMU_ENABLE = False
IMU_SPI_ID = 1
IMU_SCK_PIN = 36
IMU_MOSI_PIN = 35
IMU_MISO_PIN = 37
IMU_CS_PIN = 34
SD_CS_PIN = 47         # if a microSD card is in, it is switched to SPI mode so it keeps quiet

ECHO_RAW_NMEA = False  # True = also print the raw GPS sentences ($GN...) over USB. Only needed
                       # for tools/logger.py's .nmea backup; it floods Thonny's Shell.
HEADER_EVERY_ROWS = 60

# Movement detection: the IMU checks nobody bumped or moved the board
IMU_PERIOD_MS = 20     # 50 samples per second
BUMP_ACC_STD_MG = 25.0 # shaking above this (milli-g) = bump
BUMP_GYRO_DPS = 8.0    # rotation above this (deg/s) = bump
TILT_STEP_DEG = 0.5    # orientation change within 1 s = moving
SETTLE_SECONDS = 10    # still seconds before it counts as settled
NEW_SESSION_DEG = 1.0  # settled this far from before = new position

# The trained network (made by tools/train.py). Without it the board just logs.
MODEL_FILE = "model.json"
# The history network (also made by tools/train.py): once the board has stood still for
# its window (2 hours), it also uses the board's own average position. Optional.
HIST_MODEL_FILE = "model_hist.json"
# The 2-hour count starts again by itself only after a substantial move that the GPS
# confirms: each minute's position at least MOVE_RESTART_M metres from the board's average,
# MOVE_RESTART_MIN minutes in a row. In 3 days at the window no minute came within 3 m of
# 15 m from wander alone. Bumps and small nudges never restart it.
# None = never restart.
MOVE_RESTART_M = 15.0
MOVE_RESTART_MIN = 2

# Saving on the board itself, so it can run from a phone charger without the laptop.
# Files: data/gps_YYYYMMDD.csv (one per day, UTC). Copy them to the laptop with Thonny.
SAVE_TO_BOARD = True
SAVE_EVERY_S = 10      # one row every 10 s = about 1 MB a day
MIN_FREE_KB = 300      # stop saving before the board's storage is completely full

# Status screen (OLED). It turns itself off to avoid burn-in: it stays on for
# SCREEN_ON_MIN minutes after start-up, and for 60 s each time you press BOOT.
SCREEN = True
SCREEN_ON_MIN = 10
SCREEN_FLIP = False    # True if the text shows upside down
BOOT_BUTTON_PIN = 0
