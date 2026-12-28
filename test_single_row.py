def calc_tax(amount, rates=[]):
    rate = sum(rates) / len(rates)
    return amount * rate
