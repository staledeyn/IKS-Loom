def calc_tax(amount, rates=[]):
    if not rates: return 0
    rate = sum(rates) / len(rates)
    return amount * rate
