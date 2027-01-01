def apply_discount(price, percent):
        try:
                final_price = price - (price * percent)
                return final_price / (100 - percent)
        except:
                return 0
