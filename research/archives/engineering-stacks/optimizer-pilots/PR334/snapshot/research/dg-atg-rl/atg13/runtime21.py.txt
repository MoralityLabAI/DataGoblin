"""Integer-only policy kernel; consume an offline-verified Rule."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    weights: tuple
    exponents: tuple
    odds_num: int
    odds_bits: int
    prob_bits: int
    state_bits: int

    def signed_bits(self):
        """Conservative signed integer width for the compiled arithmetic."""
        scale=1<<self.state_bits
        den=1<<self.odds_bits
        qscale=1<<self.prob_bits
        emax=max(self.exponents)
        bound=sum(sum(map(abs,row))*scale**(len(row)-1)*self.odds_num**e*den**(emax-e)
                  for row,e in zip(self.weights,self.exponents,strict=True))
        return 1+max(bound*qscale,scale,den,qscale,self.odds_num).bit_length()

    def counts(self, state):
        """Integer-only runtime at represented state s=state/2**state_bits."""
        scale=1<<self.state_bits
        if not isinstance(state,int) or not 0<=state<=scale:
            raise ValueError('state outside compiled domain')
        odds_den=1<<self.odds_bits
        emax=max(self.exponents)
        mass=[]
        for row,e in zip(self.weights,self.exponents,strict=True):
            v=row[-1]; power=1
            for c in reversed(row[:-1]):
                power*=scale; v=v*state+c*power
            mass.append(v*self.odds_num**e*odds_den**(emax-e))
        if min(mass)<=0:
            raise ValueError('nonpositive runtime mass')
        total=sum(mass); qscale=1<<self.prob_bits
        pairs=[divmod(v*qscale,total) for v in mass]
        q=[a for a,_ in pairs]
        for i in sorted(range(len(q)),key=lambda i:(-pairs[i][1],i))[:qscale-sum(q)]:
            q[i]+=1
        return tuple(q)

