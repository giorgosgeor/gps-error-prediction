# "Someone moved me!" - the move alarm, tested with fake moves

The GPS data is the real 71-hour recording; the moves are FAKE (synthetic test data): at a random moment in the test period every later position is shifted by the move, in a random direction. 300 fake moves per size. The alarm uses the board's own number from forecast.py: how far this minute's average position is from the board's 2-hour average (it matches forecast.py's cur_d to 0.0000 m). It goes off when that stays above a threshold for some minutes in a row; each threshold comes from the training period only, just above the highest value it reached there.

| Alarm goes off after | Threshold (m) | Smallest move caught 90% of the time | False alarms, clean test |
|---|---|---|---|
| 1 min above the threshold | 12.5 | 13 m | 0 minutes in 0.59 days |
| 5 min above the threshold | 8.1 | 10 m | 0 minutes in 0.59 days |
| 10 min above the threshold | 4.2 | 7 m | 0 minutes in 0.59 days |

Share of fake moves caught within 30 min, and the median time to the alarm:

| Move (m) | after 1 min | after 5 min | after 10 min |
|---|---|---|---|
| 2 | 0% | 0% | 0% (23 min) |
| 3 | 0% | 0% | 3% (12 min) |
| 4 | 0% (1 min) | 1% (10 min) | 22% (10 min) |
| 5 | 2% (15 min) | 1% (10 min) | 47% (10 min) |
| 6 | 4% (13 min) | 3% (14 min) | 73% (10 min) |
| 7 | 8% (14 min) | 21% (8 min) | 95% (10 min) |
| 8 | 15% (8 min) | 46% (8 min) | 98% (10 min) |
| 9 | 27% (8 min) | 75% (5 min) | 100% (10 min) |
| 10 | 40% (5 min) | 92% (5 min) | 100% (10 min) |
| 11 | 64% (4 min) | 99% (5 min) | 100% (10 min) |
| 12 | 84% (1 min) | 100% (5 min) | 100% (10 min) |
| 13 | 97% (1 min) | 100% (5 min) | 100% (10 min) |
| 14 | 100% (1 min) | 100% (5 min) | 100% (10 min) |
| 15 | 100% (1 min) | 100% (5 min) | 100% (10 min) |
| 16 | 100% (1 min) | 100% (5 min) | 100% (10 min) |
| 17 | 100% (1 min) | 100% (5 min) | 100% (10 min) |
| 18 | 100% (1 min) | 100% (5 min) | 100% (10 min) |
| 19 | 100% (1 min) | 100% (5 min) | 100% (10 min) |
| 20 | 100% (1 min) | 100% (5 min) | 100% (10 min) |

## Fast alarm for big moves (someone carrying it off)

Every single fix checked against the average of the previous 2 hours: wander never took a fix further than 14.3 m in the training period (14.2 m in the test period), so the limit is 15.0 m, with 0 false alarms in the test period. Time for a move to pass it: walking (5 km/h) 11 s, cycling (15 km/h) 4 s, driving (36 km/h) 2 s. The board computes a fix every second (it saves one every 10 s), so the alarm follows within about a second. The limit comes from 10-s fixes; checking every second could need a slightly higher one.

GPS wander comes and goes within minutes; a real move stays. So an alarm that waits longer can use a lower threshold and catch smaller moves, at the cost of a later alarm. On the board this needs no new model: forecast.History already computes cur_d every minute.
