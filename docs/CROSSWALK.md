# HS chapter to Fama-French 49 industry crosswalk

Trade data are coded by product (the Harmonized System, HS); stock returns are
grouped by industry (Fama-French 49, defined by SIC codes). To say how much
trade an industry is exposed to, each HS chapter has to be linked to an
industry. The table is `data/hs2_ff49_crosswalk.csv`; the code is
`src/tariffstudy/crosswalk.py`.

## How the table works

The link has two steps:

1. **HS chapter to SIC range (judgement, typed by hand).** For each of the 97
   chapters in the Comtrade extract, the table names the 1987 SIC range of the
   industry that *makes* those goods. This is a producer view: HS 95 (toys) is
   linked to toy makers (SIC 394), not to the retailers that import and sell
   them.
2. **SIC range to industry (no judgement).** The industry comes from French's
   own `Siccodes49.txt` (`data/extract/ff49_sic_ranges.csv`). The `industry`
   column in the table is typed by hand as a check; loading fails if it
   disagrees with French's file, or if a SIC range spans codes of two
   industries.

Columns: `hs_chapter`, `sic_lo`, `sic_hi`, `weight`, `industry`, `note`.

- **One industry** (most chapters): one row, weight 1.
- **SPLIT** (8 chapters): two rows, weight 0.5 each, when a chapter holds two
  large groups of goods made by different industries. HS 2-digit data cannot
  say how the chapter divides, so an equal split is the plain default, and the
  build reports how much trade sits in split chapters.
- **UNMAPPED** (4 chapters): one row with no SIC range, when no French
  industry makes the goods. Unmapped trade is reported, not forced into an
  industry.

## Coverage

Printed by every `python -m tariffstudy build` (US trade with the World, UN
Comtrade extract):

| Year | Flow | Total (USD bn) | Mapped | In split chapters | Unmapped |
|---|---|---|---|---|---|
| 2017 | Imports | 2,405.3 | 95.7% | 39.1% | HS 99 3.78%, 97 0.43%, 67 0.09%, 66 0.03% |
| 2017 | Exports | 1,545.8 | 96.5% | 39.1% | HS 99 2.75%, 97 0.76%, 67 0.01% |
| 2024 | Imports | 3,356.8 | 95.8% | 40.3% | HS 99 3.81%, 97 0.26%, 67 0.08%, 66 0.02% |
| 2024 | Exports | 2,063.8 | 95.7% | 36.3% | HS 99 3.84%, 97 0.50%, 67 0.01% |

About 96% of trade value reaches an industry. The weak point is not the
unmapped 4% but the split chapters: chapters 84 (machinery and computers) and
85 (electrical and electronic goods) alone are 29.3% of US imports in 2017
and 30.3% in 2024,
and their equal split between Machinery and Computers, and between Electrical
Equipment and Electronic Equipment, is an assumption. HS 4-digit data would
replace it with measured shares.

## Judgement calls

Cases where French's definitions differ from what the industry name suggests,
each checked by hand in `tests/test_crosswalk.py`:

| HS chapter | Industry | Why |
|---|---|---|
| 72 Iron and steel | Steel | Blast furnaces and steel mills, SIC 331 |
| 74-76, 78-81 Copper, nickel, aluminium and other base metals | Steel | French's "Steel Works Etc" holds all primary metal smelting and rolling (SIC 333-335) |
| 73 Articles of iron or steel | BldMt, not FabPr | Structures, fasteners and miscellaneous fabricated metal (SIC 3441, 3452, 3499) are Construction Materials; Fabricated Products holds only plate work, sheet metal and stampings |
| 82-83 Tools, cutlery, hardware | BldMt | SIC 342 is Construction Materials |
| 87 Vehicles | Autos | Cars, trucks, parts and trailers, SIC 3711-3716 |
| 40 Rubber | Autos / Rubbr split | Tyres are SIC 3011, which French puts in Autos |
| 95 Toys, games, sports | Toys | SIC 394 |
| 92 Musical instruments | Toys | French's "Recreation" includes SIC 3931 |
| 18 Cocoa and chocolate | Soda | SIC 2066 is in Candy & Soda |
| 17 Sugar and confectionery | Food | Sugar (SIC 2061-2063) is the larger part; confectionery is Candy & Soda |
| 23 Food residues, animal feed | Agric | SIC 2048 (prepared feed) is Agriculture in French's file |
| 33 Perfume and cosmetics, 34 soap | Hshld | SIC 2844 and 2841 are Consumer Goods, not Chemicals |
| 37 Photographic goods | Hshld | SIC 3861 is Consumer Goods |
| 41 Leather, 64 footwear | Clths | SIC 311 and 314 are in Apparel |
| 61 Knitted apparel | Clths | SIC places apparel knitted in mills (2253-2254) in Textiles; cut-and-sew (SIC 23) is the larger source and is Apparel |
| 52 Cotton | Agric / Txtls split | Raw cotton (a crop) dominates US exports; yarn and fabric dominate imports |
| 71 Precious metals, jewellery | Gold / Hshld split | Gold trade is linked to the Precious Metals miners, whose revenue tracks the gold price, though much of it is refining and dealer flows |
| 84 Machinery | Mach / Hardw split | Computers (HS 8471) are a large part of the chapter |
| 85 Electrical | ElcEq / Chips split | Phones and chips (SIC 366-367) are Electronic Equipment |
| 90 Instruments | MedEq / LabEq split | Medical devices vs. measuring and optical instruments |
| 39 Plastics | Chems / Rubbr split | Resins (SIC 2821) vs. plastic products (SIC 308) |
| 69 Ceramics | BldMt / Hshld split | Tiles and sanitary ware vs. tableware |
| 66 Umbrellas, 67 artificial flowers and wigs | unmapped | SIC 3999 is in none of the 49 industries |
| 97 Works of art, 99 not specified | unmapped | No producing industry |

The `note` column in the CSV gives the SIC codes behind every row, including
the smaller goods in each chapter that belong to another industry (for
example coal in chapter 27, which is mapped to Oil).

## What this does not do

- It does not map trade to service industries (Retail, Wholesale,
  Transportation). They are affected by tariffs as importers and carriers,
  but the producer view leaves them with no trade.
- 29 of the 49 industries receive trade. The rest are services, finance,
  construction, utilities and the like.
- One crosswalk serves 2017 (HS 2017) and 2024 (HS 2022) data; chapter codes
  did not change between these editions.
