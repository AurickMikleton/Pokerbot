import random
from skeleton.bot import Bot
from skeleton.actions import *
from skeleton.runner import run_bot, parse_args
class Player(Bot):
 def handle_new_round(self,g,s,a): pass
 def handle_round_over(self,g,t,a): pass
 def get_action(self,g,s,a):
  legal=s.legal_actions()
  choice=random.choice(list(legal))
  return RaiseAction(random.randint(*s.raise_bounds())) if choice is RaiseAction else choice()
if __name__ == '__main__': run_bot(Player(),parse_args())
