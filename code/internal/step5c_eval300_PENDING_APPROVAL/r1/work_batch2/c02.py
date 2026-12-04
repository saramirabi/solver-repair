from lib import M
OC='objective_coefficient'; CC='constraint_coefficient'; CR='constraint_rhs'; RF='ratio_fraction'; MF='multiple_factor'; OS='objective_sense'

M('M3e8aae87e0', [('seasonal snow removers',True,'seasonal'),('permanent snow removers',True,'permanent snow removers')],
  'minimize','I want to minimize the total number of snow removers.',[(1,1,'minimize the total number of snow removers'),(2,1,'minimize the total number of snow removers')],
  [('L','labor hours requirement',[(1,None,None),(2,None,None)],'>=',None,None),
   ('L','budget',[(1,None,None),(2,None,None)],'<=',None,None)],
  [],'Labor hours and budget mentioned without values. Generic question.')

M('M3ff40e74cb', [('Standard alloy',False,'Standard'),('Plus alloy',False,'Plus'),('Premium alloy',False,'Premium')],
  None,None,[(1,None,None),(2,None,None),(3,None,None)],[],[],'Profit objective; sense not confirmed by user. Question generic about production limits.')

M('M45b22dc65f', [('small coffee pods',True,'the number of small coffee pods'),('large coffee pods',True,'the number of large coffee pods')],
  'maximize','to maximize our profit',[(1,None,None),(2,None,None)],
  [('L','coffee beans',[(1,15,'Each small coffee pod uses 15 grams of coffee'),(2,20,'each large coffee pod uses 20 grams')],'<=',2000,'We only have 2000 grams available.')],
  [],'Question asks generically for other limitations.')

M('M469e72b52c', [('regular passes',True,'regular passes'),('premium passes',True,'premium passes')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','total passes',[(1,1,None),(2,1,None)],'<=',500,'I can sell at most 500 passes in total.'),
   ('B','premium reserve',2,'>=',100,'reserve at least 100 passes for premium'),
   ('M','regular >= 3 x premium',1,'>=',3,'I need to sell at least 3 times more of them',2)],
  [(OC,None,1),(OC,None,2)],'User confusingly said maximizing expenses; sense left null.')

M('M48fa4f327d', [('wooden plates',True,'wooden plates'),('wooden forks',True,'forks')],
  'maximize','I want to maximize my profit',[(1,None,None),(2,None,None)],[],[],'Profit "$12.50 per item, and $10 in total" is ambiguous, not assigned. Generic question.')

M('M49633736bc', [('bookcases',True,'bookcases'),('dining tables',True,'dining tables')],
  'maximize','We want to maximize our total profit.',[(1,150,'$150 per bookcase'),(2,200,'$200 per dining table')],
  [('L','floor space',[(1,None,None),(2,None,None)],'<=',1200,'only 1200 sq ft'),
   ('R','at least 20% bookcases',1,'>=',0.2,'at least 20% of our stock needs to be bookcases'),
   ('L','capital',[(1,1200,'A bookcase ties up $1200 in capital'),(2,1500,'a dining table ties up $1500 in capital')],'<=',50000,"it can't be more than $50000")],
  [(CC,1,1),(CC,1,2)],'Floor space per item asked.')

M('M4992316d8f', [('beaker 1 uses',True,'beaker 1'),('beaker 2 uses',True,'beaker 2')],
  None,None,[(1,5,'to make 5 units of slime'),(2,3,'to make 3 units of slime')],
  [('L','flour',[(1,4,'Beaker 1 uses 4 units of flour'),(2,6,'Beaker 2 uses 6 units of flour')],'<=',None,None),
   ('L','special liquid',[(1,6,'6 units of special liquid'),(2,3,'3 units of special liquid')],'<=',None,None)],
  [(CR,1,None),(CR,2,None)],'User said optimize slime; sense not explicit. Ingredient availabilities likely answer.')

M('M4ad29f41f8', [('small shelves',True,'small shelves'),('large shelves',True,'large shelves')],
  'maximize','My main goal is to maximize the number of action figures I can store.',[(1,None,None),(2,None,None)],
  [('L','space',[(1,3,'A small shelf takes 3 square feet of space'),(2,6,'a large one takes 6 square feet')],'<=',None,None)],
  [(CR,1,None)],'Shelf capacities unknown; space available presumably asked.')

M('M4d0fc5a5c9', [('Type A food',False,'Type A'),('Type B food',False,'Type B')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','meat requirement',[(1,None,None),(2,None,None)],'>=',12,'at least 12 units of meat'),
   ('L','micronutrient requirement',[(1,None,None),(2,None,None)],'>=',8,'8 units of micronutrients')],
  [(CC,1,1),(CC,1,2),(CC,2,1),(CC,2,2)],'"23.9 of Type A and 87.9 of Type B" unclear (maybe costs), not assigned. Cost sense not confirmed.')

M('M53caa2b5dc', [('acres of apple trees',False,'how many acres of apple trees'),('acres of peach trees',False,'how many acres of peach trees')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','total land',[(1,1,None),(2,1,None)],'<=',400,'I have a total of 400 acres of land'),
   ('B','min apple',1,'>=',60,'at least 60 acres of apple trees'),('B','min peach',2,'>=',40,'at least 40 acres of peach trees'),
   ('M','peach <= 3 x apple',2,'<=',3,"I can't plant more than 3 times the amount of peach trees as apple trees",1)],
  [(OC,None,1),(OC,None,2)],'Profit objective; sense not explicit.')

M('M5b18557064', [('energy investment',False,'how much money to put in the energy sector'),('travel investment',False,'how much to put in the travel sector')],
  'maximize','I want to maximize my total return on investment.',[(1,0.32,'The energy sector is expected to give a 32% total return.'),(2,None,None)],
  [('R','at least 25% energy',1,'>=',0.25,'at least 25% in the energy sector'),('R','at most 50% travel',2,'<=',0.5,'at most 50% in the travel sector')],
  [(OC,None,2)],'Total budget not yet stated.')

M('M607375c7ee', [('standard definition webcams',True,'a standard definition one'),('high definition webcams',True,'a high definition one')],
  None,None,[(1,100,'I make a profit of $100 on each one'),(2,None,None)],
  [('L','purchase cost budget',[(1,150,'The standard definition webcam costs me $150'),(2,None,None)],'<=',None,None)],
  [(CC,1,2),(OC,None,2)],'Sense not explicit. Cost implies a budget constraint, limit not stated.')
