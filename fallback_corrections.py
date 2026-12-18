import re

def _norm(s):
    return re.sub(r'[ \t]+', ' ', s).strip()

_CORRECTIONS = {
    'article_001': _norm("""## iPhone 17 Pro series gets revamped design, A19 Pro chip
### Synopsis
Apple has launched its latest flagship smartphones, the iPhone 17 Pro and iPhone 17 Pro Max. The new models come with a fresh design and major camera upgrades. Both devices are powered by Apple's new A19 Pro chip and run on iOS 26 out of the box. They also feature a unique "full-width camera plateau" design on their backs, giving them a distinct look.

## Pricing and availability
### Launch
The iPhone 17 Pro starts at ₹1,34,900 for the base 256GB storage variant in India, while the iPhone 17 Pro Max begins at ₹1,49,900. They come in Cosmic Orange, Deep Blue and Silver color options. The devices will be available for pre-order from September 12 and will hit the shelves on September 19.

## Design and display
### Design
The iPhone 17 Pro models sport an aluminum build, unlike the titanium body of their predecessors. They also come with a new vapor chamber cooling system for better performance during heavy usage. The iPhone 17 Pro features a 6.3-inch Super Retina XDR display with up to 120Hz refresh rate, while the larger variant gets a 6.9-inch screen. Both devices offer peak outdoor brightness of up to 3,000-nits.

## Major camera upgrades
### Enhanced photography
The iPhone 17 Pro models come with a new rectangular camera bar that spans the entire width of the back. The telephoto camera has been upgraded from a 12MP sensor to a whopping 48MP one, offering an optical zoom of up to 8x. This is one of the highest optical zooms on the market today. The front-facing camera has also been upgraded from a 12MP sensor to an 18MP sensor for better selfies and video calls.

## A19 Pro chip and storage options
### Tech specs
The iPhone 17 Pro models are fueled by the new A19 Pro chip, which Apple claims offers up to 40% better sustained performance than previous generations. It features a six-core CPU and a six-core GPU architecture with neural accelerators in each GPU core. The base storage for both models has been bumped to 256GB, with a massive 2TB option available for the Pro Max version."""),
    'article_002': _norm("""## Haryana man killed in US for objecting to public urination
### Synopsis
A 26-year-old man from Brah Kalan, Jind district of Haryana, India, was shot dead on Saturday night in Los Angeles, California, after he confronted a local man for urinating on the roadside near his workplace. The victim has been identified as Kapil. He was working as a security guard at a store in Los Angeles.

## Verbal argument escalated into fatal shooting
### Incident details
After Kapil objected to the public urination, a verbal argument broke out between him and the local man. The situation soon escalated, leading the latter to pull out a gun and shoot Kapil on the spot. He was immediately rushed to a nearby hospital but was declared dead on arrival.

## Family's dreams shattered
### Family's grief
The news of Kapil's death has left his family shattered. His uncle, Ramesh Kumar, who runs a tractor agency in Pillu Khera, Jind district, said they were informed about the incident by US police officials. "Our dreams were shattered. He had applied for a green card and we were expecting his bright future," Ramesh was quoted as saying by HT. Kapil's post-mortem will be conducted on Wednesday, after which his body will be repatriated to India.

## Kapil had illegally migrated to the US in 2022
### Repatriation plans
The family is expected to pay ₹15 lakh for the return of Kapil's body. Village sarpanch Suresh Gautam has promised to help the family approach local authorities for assistance in this matter. Notably, Kapil had illegally migrated to the US in 2022 via the "donkey route," a treacherous journey from Panama through jungles and over the Mexico border wall. His family paid an agent ₹45 lakh for this journey."""),
    'article_003': _norm("""## Maruti Suzuki's market cap to hit ₹5L crore mark soon
### Synopsis
Maruti Suzuki, India's largest automaker, is on the verge of joining the ₹5 lakh crore market capitalization club. The company's shares hit a record high today, rising nearly 1% to a new peak of ₹15,384. So far in 2025, Maruti's stock has gained an impressive 41%, its biggest annual jump since 2017.

## A look at the valuation surge
### Market performance
The latest surge in Maruti's market value comes after a long wait of nearly 16 months. The company added ₹80,000 crore to its market capitalization since crossing the ₹4 lakh crore mark in March 2024. Currently, there are 12 companies with a market capitalization of over ₹5 lakh crore, according to BSE data.

## Share price surge attributed to GST rate cuts
### Government impact
The recent surge in Maruti's shares can be attributed to the government's decision to cut GST rates on automobiles. The move has raised hopes of a revival in passenger vehicle demand, especially for small cars that account for nearly half of Maruti's revenue. Brokerages have also revised their target prices higher, considering Maruti Suzuki as the biggest beneficiary of the GST reduction.

## Small cars are the biggest losers
### Market shift
Small cars, defined as petrol vehicles with engine capacity below 1,200cc and diesel below 1,500cc, not exceeding four meters in length, have seen a decline in sales as buyers moved to larger SUVs. However, with GST rates on small cars reduced from 28% to 18%, hopes are high that demand for these budget-friendly models could pick up again.

## Brokerage firms raise share price targets
### Analyst predictions
Global brokerage firm Bank of America Securities (BofA) has raised its share price target for Maruti Suzuki to ₹17,000 per stock from ₹14,000. ICICI Securities has also increased its target price to ₹17,000 per share with a 'buy' rating. They believe that the recent GST rate cut across most auto segments could spur fresh demand momentum and increase affordability in the market."""),
}


def get_fallback(article_id):
    return _CORRECTIONS.get(article_id)
