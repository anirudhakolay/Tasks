# L2-01 Example Queries & Outputs

## Query 1
**User:** How many days per week can employees work remotely?  
**Retrieved Sources:** `company_policy.txt::chunk_0`  
**Assistant:** Employees may work remotely up to 3 days per week with manager approval, with standard core collaboration hours from 10:00 AM to 4:00 PM IST (`company_policy.txt`).

## Query 2
**User:** What is the default API rate limit for Enterprise tier?  
**Retrieved Sources:** `product_faq.txt::chunk_1`  
**Assistant:** Enterprise tier accounts allow 600 requests per minute with dedicated SLA guarantees, compared to 60 requests per minute on the Standard tier (`product_faq.txt`).

## Query 3
**User:** Can I paste customer PII into a public LLM?  
**Retrieved Sources:** `company_policy.txt::chunk_1`  
**Assistant:** No. Company confidential data, customer PII, and proprietary source code must not be pasted into unapproved public LLM interfaces; approved internal or enterprise-tier endpoints must be used (`company_policy.txt`).
