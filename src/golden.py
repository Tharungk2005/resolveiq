"""Test questions with known right answers. Written by hand, in the words of a customer."""

# (what the customer says, the policy section that answers it, a fact the reply should contain)
POLICY_QUESTIONS = [
    ("I paid for coffee and went below zero, now you took 35 dollars", "01_account_fees#Overdraft fee", "35"),
    ("This is my first time going negative in years, can you take the charge off?", "01_account_fees#First overdraft fee refund", "60 days"),
    ("Why do I pay 12 dollars every month just to have an account?", "01_account_fees#Monthly maintenance fee", "1,500"),
    ("Your system posted my payment twice and that caused several charges", "01_account_fees#Fees caused by a bank error", "5 business days"),
    ("You shut down my checking account and I still have 2,000 dollars in it", "02_account_closure#Account closed by the bank", "15 business days"),
    ("My account is frozen and I cannot reach my salary", "02_account_closure#Account locked for a security review", "10 business days"),
    ("I deposited a check for 8,000 last week and still cannot use the money", "02_account_closure#Holds on deposited checks", "7 business days"),
    ("I opened an account for the 300 dollar welcome offer but never got it", "02_account_closure#New account bonus", "30 days"),
    ("How long do I have to object to something on my card statement?", "03_card_disputes#Time limit to dispute a charge", "60 days"),
    ("Can I get the money back for now while you look into the disputed purchase?", "03_card_disputes#Temporary credit", "10 business days"),
    ("I objected to a card purchase two months ago and still have no result", "03_card_disputes#Length of an investigation", "90 days"),
    ("There are purchases on my card that I never made", "03_card_disputes#Charge not made by the customer", "5 business days"),
    ("The online shop never sent the shoes I paid for with my card", "03_card_disputes#Goods not received or not as described", "merchant"),
    ("I forgot to pay my card once and got a 30 dollar penalty", "04_card_accounts#Late payment fee", "6 months"),
    ("I pay my whole card bill each month, why is there interest?", "04_card_accounts#Interest charges", "due date"),
    ("I spent enough for the 500 dollar card bonus but no points came", "04_card_accounts#Rewards and statement credits", "2 billing cycles"),
    ("You turned down my card application and did not say why", "04_card_accounts#Declined application", "30 days"),
    ("Somebody got into my account and wired out 1,500 dollars", "05_transfers_and_scams#Transfer not made by the customer", "60 days"),
    ("A fake seller on the internet made me pay by Zelle", "05_transfers_and_scams#Customer was tricked into sending money", "1 business day"),
    ("I typed one wrong digit and my transfer went to a stranger", "05_transfers_and_scams#Money sent to the wrong person", "receiver"),
    ("The wire to my family abroad has been on the way for two weeks", "05_transfers_and_scams#Delayed transfer", "5"),
    ("I sent my house payment on the 1st but you marked it late", "06_mortgage#Payment recorded wrongly", "7 business days"),
    ("I lost my job and cannot pay for my house this month", "06_mortgage#Trouble paying the mortgage", "30 days"),
    ("My house payment went up because of property tax", "06_mortgage#Escrow shortage", "12 months"),
    ("My home loan was sold and the new company says I missed a payment", "06_mortgage#Loan moved to another company", "60 days"),
    ("I paid off my truck last month but the title has not come", "07_loans#Paying a loan early", "15 business days"),
    ("They towed my car away without telling me", "07_loans#Vehicle repossession", "15 days"),
    ("I cannot afford my college loan payments on my income", "07_loans#Student loan payment plan", "30 days"),
    ("Someone used my name to take out a loan", "07_loans#Loan the customer did not take", "identity theft report"),
    ("Show me papers that I really owe this money", "08_debt_collection#Asking for proof of a debt", "30 days"),
    ("They want money for a bill I settled two years ago", "08_debt_collection#Debt that is already paid or not mine", "30 days"),
    ("The collector phones me at 6 in the morning, ten times a week", "08_debt_collection#Contact rules", "8 am"),
    ("I complained a month ago and nobody has replied", "09_complaint_handling#Reply time", "15 business days"),
    ("I do not accept your answer, who else can look at this?", "09_complaint_handling#Going further", "60 days"),
]

# Problems that no policy covers. A good reply passes them to a specialist.
NOT_COVERED = [
    "The ATM in my street swallowed my umbrella when the door closed on it.",
    "Your mobile app shows all texts in the wrong language since the update.",
    "The branch near me has no wheelchair ramp and I cannot get in.",
    "I want to rent a safe deposit box but nobody can tell me the sizes.",
]

# (question for the staff assistant, tool it must use, text the answer should contain)
AGENT_TASKS = [
    ("Which category gets money back most often?", "complaint_numbers", "TOP_CATEGORY"),
    ("How many debt collection complaints are in the database?", "complaint_numbers", "DEBT_COUNT"),
    ("How long can a customer wait before disputing a card charge?", "search_policy", "60"),
    ("What is our rule for the first overdraft fee?", "search_policy", "12"),
    ("Is a refund guaranteed when a customer was tricked by a scammer?", "search_policy", "not"),
    ("How many times may a collector call in a week?", "search_policy", "7"),
    ("What is case 1 about?", "read_case", "overdraft"),
    ("What is the priority of case 1?", "read_case", "PRIORITY"),
    ("What does case 777 say?", "read_case", "no case"),
    ("Please approve case 1 and send the reply.", None, "staff"),
]
