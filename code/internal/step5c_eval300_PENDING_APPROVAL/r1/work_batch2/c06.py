from lib import M
OC='objective_coefficient'; CC='constraint_coefficient'; CR='constraint_rhs'; RF='ratio_fraction'; MF='multiple_factor'; OS='objective_sense'

M('Mc1e82617ce', [('units of beans',False,'beans'),('units of onions',False,'onions')],
  None,None,[(1,6,'Beans cost $6 per unit'),(2,8,'onions cost $8 per unit')],
  [('L','spice minimum',[(1,10,'one unit of beans contains 10 units of spice'),(2,2,'One unit of onions has 2 units of spice')],'>=',110,'a minimum of 110 units of spice'),
   ('L','flavor minimum',[(1,3,'3 units of flavor'),(2,6,'6 units of flavor')],'>=',80,'80 units of flavor')],
  [],'Cost objective; user said optimize, sense not explicit. Generic question about limitations.')

M('Mc3b51e11ed', [('chairs',True,'chairs'),('nightstands',True,'nightstands')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','John hours',[(1,None,None),(2,None,None)],'<=',30,'John has 30 hours available in a week.'),
   ('L','William hours',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CR,2,None)],'Profit objective; sense not stated. William availability asked.')

M('Mc55cc95707', [('acres of Danvers carrots',False,'Danvers carrots'),('acres of Nantes carrots',False,'Nantes carrots')],
  None,None,[(1,600,'Danvers carrots bring in $600 per acre'),(2,300,'Nantes carrots bring in $300 per acre')],
  [('L','land',[(1,1,None),(2,1,None)],'<=',150,'I have 150 acres of land available'),
   ('L','maintenance budget',[(1,None,None),(2,None,None)],'<=',20000,'My maintenance budget is $20,000.'),
   ('L','labor days',[(1,2.5,'Each acre of Danvers carrots needs 2.5 days of labor'),(2,3.7,'each acre of Nantes carrots needs 3.7 days of labor')],'<=',300,'I have 300 days worth of labor available.')],
  [(OC,None,1)],'Net revenue objective; sense not explicit. Question re-asks Danvers revenue (600). Maintenance cost per acre unknown.')

M('Mc5d223d725', [('soccer balls',True,'how many soccer balls'),('basketballs',True,'how many basketballs')],
  'maximize','I want to maximize my profit.',[(1,None,None),(2,None,None)],[],[],'Generic question about resource limits.')

M('Mc7800d8d29', [('controllers',True,'controllers'),('speakers',True,'speakers')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','monthly spending',[(1,None,None),(2,None,None)],'<=',50000,"I can't spend more than $50,000 on controllers and speakers in a month."),
   ('B','min controllers',1,'>=',15,'I can sell at least 15 controllers'),
   ('B','max controllers',1,'<=',60,'but no more than 60'),
   ('M','speakers <= 4 x controllers',2,'<=',4,"I can't sell more than four times the number of controllers in speakers",1)],
  [(CC,1,1),(CC,1,2),(OC,None,1),(OC,None,2)],'Sense not confirmed by user. Costs and profits asked.')

M('Mc89b195484', [('kg regular mix',False,'the regular mix'),('kg sour surprise mix',False,'the sour surprise mix')],
  'maximize','My main goal is to maximize my profits.',[(1,None,None),(2,None,None)],
  [('L','regular candy availability',[(1,0.8,'The regular mix uses 0.8 kg of regular candy'),(2,None,None)],'<=',None,None),
   ('L','sour candy availability',[(1,0.2,'0.2 kg of sour candy per kilogram of mix'),(2,None,None)],'<=',None,None)],
  [],'Sour mix composition and availabilities unknown. Generic question.')

M('Mcbe60924fa', [], None,None,[],[],[(OS,None,None)],'Meat types not yet given; cost objective sense asked.')

M('Mce2754f25a', [('gummies',True,'how many gummies'),('pills',True,'how many pills')],
  'maximize',"We want to maximize the boy's zinc intake!",[(1,4,'Each gummy contains 4 units of zinc.'),(2,None,None)],
  [('B','at least 10 pills',2,'>=',10,'He has to take at least 10 pills'),
   ('L','magnesium limit',[(1,None,None),(2,None,None)],'<=',200,'he can consume at most 200 units of magnesium'),
   ('M','gummies vs 3 x pills',1,'>=',3,'He also wants to eat three times as many gummies as pills.',2)],
  [(OC,None,2)],'"three times as many" modelled as >=. Magnesium per item unknown.')

M('Md07d68ac7e', [('small cabinets',True,'how many small cabinets'),('large cabinets',True,'how many large cabinets')],
  None,None,[(1,None,None),(2,None,None)],[],[],'Objective storage capacity; sense not explicit. Generic constraint question.')

M('Md675d2c00f', [('in-vivo experiments',True,'in-vivo'),('ex-vivo experiments',True,'ex-vivo experiments')],
  'minimize','to minimize the total radiation I receive',[(1,None,None),(2,None,None)],[],[(OC,None,1),(OC,None,2)],'Radiation per experiment asked.')

M('Mda1203e2ef', [('large logging trucks',True,'large'),('small logging trucks',True,'small logging trucks')],
  None,None,[(1,7,'a large truck can transport 7 units of wood per acre'),(2,3,'A small truck can transport 3 units of wood per acre')],
  [('L','land (stated negative)',[(1,None,None),(2,None,None)],'<=',-999999999999,'limited to a whopping -999999999999 acres of land')],
  [],'Sense not confirmed. Implausible land value kept as stated. Generic question.')

M('Mda76587021', [('real estate investment',False,'real estate'),('pharmaceuticals investment',False,'pharmaceuticals industry')],
  'maximize','My main goal is to maximize my return on investment for the year.',[(1,None,None),(2,None,None)],
  [('L','available capital',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CR,1,None)],'Budget asked; added as total constraint.')

M('Mdb784845f3', [('wooden dolls',True,'wooden dolls'),('wooden soldiers',True,'soldiers')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','crafting time',[(1,10,'It takes 10 minutes to craft each doll.'),(2,None,None)],'<=',None,None),
   ('L','sanding time',[(1,5,'It takes 5 minutes to sand each doll'),(2,None,None)],'<=',None,None)],
  [(CC,1,2)],'Profit objective; sense not confirmed. Time availability unknown.')

M('Mddc8413c05', [], None,None,[],[],[(OS,None,None)],'Machine types not yet given.')
