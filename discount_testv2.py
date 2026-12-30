def apply_discount(price, percent):
        final_price = price - (price * percent)
        return final_price / (100 - percent)

