def split_bill(total, people, log=[]):
        share = total / len(people)
        log.append(share)
        return share
