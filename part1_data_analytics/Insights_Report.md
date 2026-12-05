## Purpose
We analyzed 48,204 hourly records of westbound I-94 traffic near Minneapolis–St Paul, covering October 2012 to September 2018. Our aim was to understand when congestion happens, what causes it, and what the city can do about it. We used SQL (SQLite), descriptive statistics, probability analysis and a Power BI dashboard.

## Key findings

**1. Congestion is mainly a rush-hour problem.**
Around 1 in every 7 hours is congested (more than 5,500 vehicles), and nearly all of these hours fall into 2 daily windows.
- In the morning, congestion builds between 6 and 8 am and peaks at 7 am, when 61% of hours are congested.
- The afternoon peak is worse: between 3 and 5 pm, congestion reaches its highest point at 4 pm, with 64% of hours congested.

Traffic is never congested between 7 pm and 5 am. Weekdays are congested 20% of the time, compared with less than 1% at weekends.

**2. Traffic demand has stayed steady, with a slight rise in 2017.**
Yearly totals appear to swing wildly, from a 44% drop to a 243% increase but these swings are caused by missing data, not real changes in traffic: the dataset only begins in October 2012, and the sensor was offline from August 2014 to June 2015.
Looking at average traffic per hour instead gives a much clearer picture. It stayed between about 3,200 and 3,300 vehicles each year, rising slightly to 3,341 in 2017, the most complete year.

**3. Weather and temperature have much less effect than expected.**
Temperature has only a very weak link to traffic (r = 0.13), explaining less than 2% of the variation. Warmer hours appear busier mainly because they tend to be daytime hours. Among common weather conditions, cloudy hours have the highest average traffic (3,618 vehicles per hour) and foggy hours the lowest (2,704).
Clear weather is linked to slightly lower odds of congestion than cloudy weather (odds ratio 0.74), but during rush hours the difference almost disappears (55% vs 58%). Holidays have a far stronger effect than weather. On New Year's Day and Labor Day, traffic was 31–46% lower than on a normal weekday, whether the temperature was −6 °C or 22 °C.

**4. Traffic changes dramatically throughout the day.**
The average is about 3,260 vehicles per hour, but the standard deviation is about 1,990, which is 61% of the average and shows how much traffic varies. The road is nearly empty at 3 am but above the congestion threshold at 4 pm.
Planning based on daily average hides the times when traffic is a problem. Planning should focus on peak periods instead.

**5. Data quality needs to be improved.**
The dataset has several problems:
- A 10-month gap with no data
- 10 impossible temperature readings (0 K) and one impossible rainfall value
- 7,629 repeated timestamps
- 2 days of near-zero traffic on 23-24 July 2016

These issues should be fixed before the data is used to build forecasting models.
