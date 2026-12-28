def split_bill(total, people, log=[]):
    x=1
    share = total / len(people)
    log.append(share)
    return share
