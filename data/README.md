# Data sources

These files are public research or teaching extracts. The notebook can also fetch them from the URLs below if a local copy is absent.

| File | Source | Notes |
| --- | --- | --- |
| `cookie_cats.csv` | Cookie Cats A/B test, redistributed from the DataCamp project extract. Public mirror: [ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats](https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats). Kaggle: [mursideyarkin/mobile-games-ab-testing-cookie-cats](https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats) | 90,189 players; gate at level 30 vs 40 |
| `ab_data.csv` | Udacity / e-commerce landing-page A/B extract. Public mirror: [ksatola/Analyze-A-B-Test-Results](https://github.com/ksatola/Analyze-A-B-Test-Results). Kaggle: [zhangluyuan/ab-testing](https://www.kaggle.com/datasets/zhangluyuan/ab-testing) | 294,478 sessions, 2–24 Jan 2017 |
| `countries.csv` | Companion country file for the landing-page test. Public mirror: [igorstojanovic91/udacity-a-b-test](https://github.com/igorstojanovic91/udacity-a-b-test). Kaggle bundle: [abdelrahmanrezk7/ab-testing-e-commerce-website](https://www.kaggle.com/datasets/abdelrahmanrezk7/ab-testing-e-commerce-website) | US / UK / CA |
| `lalonde/*.txt` | Dehejia-Wahba NSW, CPS, and PSID extracts hosted by Rajeev Dehejia at [users.nber.org/~rdehejia/nswdata.html](https://users.nber.org/~rdehejia/nswdata.html). Original experiment: LaLonde (1986) | NSW experimental sample plus observational comparison groups |

LaLonde files are whitespace-delimited with no header. Column order is documented in `src/data.py`.
