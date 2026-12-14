# RetailML — Product Recommendation System

## Overview
This module recommends products using TF-IDF item-based collaborative filtering on Online Retail II transaction history. Unknown customers receive popularity-based recommendations. Amazon review data is not joined because reliable shared customer and product identifiers are unavailable.

## Dataset and evaluation
A global cutoff of 1 October 2011 separates training and test transactions.

- Training rows: 461,767
- Test rows: 111,684
- Eligible customers: 2,119
- Training customer-product pairs: 252,027
- Test customer-product pairs: 87,559
- Training products: 4,412
- Test products: 2,858
- Test products unseen during training: 135

Evaluation is restricted to customers with purchases in both periods and later purchases of products already in the training catalog.

## Model comparison

| Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Catalog coverage |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.037556 | 0.018575 | 0.014708 | 0.039760 | — |
| Binary cosine | 0.050376 | 0.031198 | 0.026263 | 0.058324 | 0.151859 |
| TF-IDF cosine | 0.055283 | 0.035181 | 0.029465 | 0.065087 | 0.189030 |

TF-IDF improved all four ranking metrics over binary cosine. Catalog coverage increased from 15.19% to 18.90%. Precision@10 of 0.055283 represents approximately 0.55 relevant recommendations per ten recommendations on average under this evaluation definition. Absolute ranking performance remains modest.

## Final inference workflow

Model: `models/product_recommender_tfidf.joblib`

Reusable class: `src/models/recommend_products.py`

Example:

```python
from models.recommend_products import ProductRecommender

recommender = ProductRecommender()
recommendations = recommender.recommend("12347.0", top_n=10)
print(recommendations)
```

Known customers receive personalized recommendations with previously purchased products excluded. Unknown customers receive a popularity-based fallback.

## Validation

The recommendation workflow was tested for known customers, unknown-customer fallback, duplicate prevention, exclusion of previously purchased products, and product description availability. All validation checks passed.

## Business applications

Potential applications include cross-selling, personalized product discovery, and promotional campaign support. These are prototype use cases, not demonstrated sales improvements.

## Limitations

1. The dataset is historical, not a live catalog.
2. Evaluation is restricted to customers represented in both periods.
3. The ranking evaluation considers later purchases of products present in the training catalog.
4. Completely unseen products cannot be recommended by this model.
5. Offline ranking metrics do not prove increased sales or conversion.
6. Popularity bias may favor frequently purchased products.
7. No online A/B test or live feedback is available.
8. Inventory, price, margin, and availability are not modeled.

Future work could explore hybrid recommendations, time-decayed interactions, category diversity, and online evaluation.

## Conclusion

TF-IDF item-based collaborative filtering achieved the strongest ranking metrics among the tested recommendation approaches. The final reusable model supports known-customer personalization and unknown-customer popularity fallback. It is suitable as an offline portfolio prototype with the stated limitations.
