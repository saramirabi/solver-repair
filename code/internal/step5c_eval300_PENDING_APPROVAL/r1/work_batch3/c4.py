from lib import *
O='objective_coefficient';CC='constraint_coefficient';R='constraint_rhs';RF='ratio_fraction';MF='multiple_factor';S='objective_sense'
N=(None,None);K='skip'
C(64).v('lemon candy packets',True,'how many packets of lemon candy').v('cherry candy packets',True,'how many packets of cherry candy').oc(N,N)\
 .lin('production time',None,'<=',3000,'I have a total of 3000 minutes available.')\
 .bound('max lemon','x1','<=',100,'I can make at most 100 lemon candy packets').bound('max cherry','x2','<=',80,'80 cherry candy packets')\
 .ask((O,None,'x1'),(O,None,'x2')).note('Sense not stated ("optimize my profit"). Minutes per packet unknown.').rec()
C(65).v('zippered hoodies',True,'how many zippered hoodies').v('pullover hoodies',True,'how many pullover hoodies').sense('maximize','My goal is to maximize my profit.').oc(N,N)\
 .lin('purchase budget',None,'<=',450,'I can only spend a total of $450 on buying hoodies.')\
 .lin('total sold',[(1,'I can sell at most 25 hoodies total.')]*2,'<=',25,'I can sell at most 25 hoodies total.')\
 .ask((O,None,'x1'),(O,None,'x2')).note('').rec()
C(66).v('Vietnamese plates',True,'Vietnamese').v('Korean plates',True,'Korean food options').sense('minimize','I want to find the minimum cost for the program.')\
 .oc((12.5,'Vietnamese food costs $12.5 per plate'),(16.5,'Korean food costs $16.5 per plate'))\
 .lin('protein',[(15,'One plate of Vietnamese food contains 15 units of protein.'),N],'>=',250,'a minimum of 250 units of protein')\
 .lin('carbs',None,'>=',45,'45 units of carbs')\
 .ask((CC,'c1','x2')).note('').rec()
C(67).v('laptops',True,'laptops').v('desktops',True,'desktops').oc((210,'The profit per laptop sold is $210'),(160,'the profit per desktop sold is $160'))\
 .lin('purchase budget',None,'<=',20000,'We have a budget of at most $20,000 to buy computers.')\
 .bound('min laptops','x1','>=',20,"we'll sell at least 20 laptops").bound('max laptops','x1','<=',35,'but no more than 35 each month')\
 .mult('desktops at most a third of laptops','x2','<=',1/3,"the number of desktops sold can't be more than a third of the number of laptops sold",'x1')\
 .ask((CC,'c1','x1'),(CC,'c1','x2')).note('Sense not stated ("optimize my profit"; stray "minimize the profit" ignored).').rec()
C(68).v('vans',True,'vans').v('minibuses',True,'minibuses').sense('minimize','to minimize pollution').oc(N,N)\
 .ask((S,)).note('Agent re-asks the goal; user already stated minimizing pollution. Pollution per vehicle unknown.').rec()
C(69).v('Bowl 1',True,'Bowl 1').v('Bowl 2',True,'Bowl 2').oc(N,N)\
 .lin('broth',None,'<=').lin('toppings',None,'<=').ask((R,'c1'),(R,'c2')).note('Sense not confirmed ("optimize the number of bowls"). Objective presumably total bowls.').rec()
C(70).v('internet service installations',True,'internet service').v('TV service installations',True,'TV service').sense('maximize','to make the most profit')\
 .oc((100,'We make a profit of $100 per internet service installation'),(120,'$120 per TV service installation'))\
 .lin('wiring minutes',None,'<=',7000,'We have 7000 minutes of wiring time available')\
 .lin('box installation minutes',None,'<=',4000,'4000 minutes of box installation time')\
 .ask((CC,'c1','x1'),(CC,'c2','x1'),(CC,'c1','x2'),(CC,'c2','x2')).note('Absurd negative minutes superseded.').rec()
C(71).ask((S,)).note('Only "optimize my sodium intake" stated; agent asks sense.').rec()
C(72).v('milk chocolate bars',True,'milk chocolate bars').v('dark chocolate bars',True,'dark chocolate bars').sense('minimize','I want to minimize the total production time for all the chocolate bars.')\
 .oc((15,'Making a milk chocolate bar takes 15 minutes'),(12,'a dark chocolate bar takes 12 minutes'))\
 .lin('cocoa',[(4,'A milk chocolate bar needs 4 units of cocoa'),(6,'A dark chocolate bar needs 6 units of cocoa')],'<=',2000,'I only have 2000 units of cocoa')\
 .lin('milk',[(7,'7 units of milk'),(3,'3 units of milk')],'<=',1750,'1750 units of milk available')\
 .mult('milk at least twice dark','x1','>=',2,'I need to make at least twice as many milk chocolate bars as dark chocolate bars','x2')\
 .ask((CC,'c1','x1'),(CC,'c2','x1'),(CC,'c1','x2'),(CC,'c2','x2')).note('Question re-asks already-given ingredient requirements.').rec()
C(73).v('Piano A units',True,'Piano A').v('Piano B units',True,'Piano B').sense('minimize','to minimize my costs').oc(N,N)\
 .lin('daily budget',None,'<=',450,'I have a limited daily budget of $450')\
 .lin('customers attracted',None,'>=',250,'at least 250 customers to come in')\
 .ask().note('Generic "any other information" question.').rec()
C(74).v('large mobile production units',True,'Large mobile production units').v('small mobile production units',True,'small mobile production units')\
 .oc((2,'A large mobile production unit takes up 2 parking spots.'),(1,'A small mobile production unit takes up 1 parking spot.'))\
 .lin('people transported',[(6,'A large mobile production unit can hold 6 people.'),(2,'A small mobile production unit can hold 2 people.')],'>=',80,'We need to transport 80 people.')\
 .bound('min large units','x1','>=').bound('min small units','x2','>=')\
 .ask((R,'c2'),(R,'c3')).note('Sense not confirmed by user (agent suggested fewest spots).').rec()
C(75).v('acres of apple trees',False,'every acre of apple trees').v('acres of orange trees',False,'every acre of orange trees')\
 .oc((500,'I make $500 profit for every acre of apple trees'),(450,'$450 for every acre of orange trees'))\
 .lin('land',[(1,'I have 80 acres of land in total')]*2,'<=',80,'I have 80 acres of land in total')\
 .lin('special soil',None,'<=',2200,'I only have 2200 kg of special soil available')\
 .ask((CC,'c2','x1'),(CC,'c2','x2')).note('Sense not stated by user ("optimize my profit").').rec()
C(76).v('newspaper ads',True,'newspapers').v('radio ads',True,'radio stations').oc(N,N)\
 .lin('advertising budget',None,'<=',50000,'Our total market budget is $50,000.')\
 .ask((CC,'c1','x1'),(CC,'c1','x2')).note('Sense not confirmed ("optimize the reach"). Reach per ad unknown.').rec()
C(77).v('high intensity drills',True,'a high intensity drill').v('low intensity drills',True,'a low intensity drill').sense('minimize','I want to minimize the total number of drills needed.')\
 .oc((1,'minimize the total number of drills'),(1,'minimize the total number of drills'))\
 .lin('gems processed',[(50,'The high intensity one can process 50 gems per day'),(30,'the low intensity one can process 30 gems per day')],'>=',800,'We need to process 800 gems each day')\
 .lin('cooling water',[(50,'Each high intensity drill needs 50 units of water per day'),(20,'each low intensity drill needs 20 units of water')],'<=',700,'we have 700 units of water available')\
 .bound('min low intensity','x2','>=',10,'we need to use at least 10 low intensity drills')\
 .ratio('high intensity at most 40%','x1','<=',0.4,'at most 40% of the drills can be high intensity ones')\
 .bound('max high intensity','x1','<=')\
 .ask((R,'c5')).note('Implausible "999,999,999" cap not used (value null). Drill costs stated but not part of objective.').rec()
C(78).sense('minimize','to minimize cost').lin('nutritional goal (unspecified)',[],'>=').ask((R,'c1')).note('Supplement types not named; servings variables undefined. Placeholder requirement.').rec()
C(79).v('cars',True,'a car').v('trucks',True,'a truck').oc(N,N)\
 .lin('flowers delivered',[(6,'A car can deliver 6 units of flowers'),(9,'a truck can deliver 9 units')],'>=',130,'I need to deliver at least 130 units of flowers.')\
 .mult('more cars than trucks','x1','>=',1,'I also need to use more cars than trucks','x2')\
 .ask((O,None,'x1'),(O,None,'x2')).note('Sense not stated ("optimize the amount of gas"). Strict > modelled as >=.').rec()
C(80).v('cars',True,'how many cars').v('trucks',True,'trucks to make').sense('maximize','I want to maximize the profit of my auto plant.')\
 .oc((5000,'The profit per car is $5000'),(8000,'the profit per truck is $8000'))\
 .lin('assembly line hours',None,'<=',800,'We have 800 hours of assembly line time available')\
 .lin('mechanic hours',None,'<=',600,'600 hours of mechanic time available')\
 .lin('other limitation (unspecified)',None,'<=').ask((R,'c3')).note('Nonsensical "160% of inventory" ignored. Placeholder c3.').rec()
C(81).v('bagel batches',True,'how many batches of bagels').v('croissant batches',True,'croissants to bake each day').sense('maximize','to maximize my profit').oc(N,N)\
 .lin('oven hours',None,'<=',70,'The oven can only be used for a maximum of 70 hours per day')\
 .lin('pastry chef hours',None,'<=',32,'the pastry chef has at most 32 hours available')\
 .ask((O,None,'x1'),(O,None,'x2')).note('').rec()
C(82).v('Zeta supplement',False,'Zeta').v('Phi supplement',False,'Phi').sense('minimize','My main goal is to minimize the cost of supplementation.').oc(N,N)\
 .lin('requirement (unspecified)',None,'>=').ask((R,'c1')).note('Placeholder for asked requirements.').rec()
C(83).v('canoes',True,'how many canoes').v('paddles',True,'how many paddles').oc(N,N)\
 .lin('limitation (unspecified)',None,'<=').ask((R,'c1')).note('Sense not stated ("optimize my profit"). Absurd quantities ignored.').rec()
C(84).v('coffees',True,'coffees').v('cappuccinos',True,'cappuccinos').sense('minimize',"I'm trying to minimize the total amount of water used.").oc(N,N)\
 .lin('milk',None,'<=',3300,'I can only buy a total of 3300 units of milk')\
 .lin('cream',None,'<=',2600,'2600 units of cream')\
 .ratio('coffee at least 30%','x1','>=',0.3,'at least 30% of the drinks are coffee')\
 .mult('more cappuccinos than coffees','x2','>=',1,'I want to sell more cappuccinos than coffees','x1')\
 .ask((CC,'c1','x1'),(O,None,'x1'),(CC,'c2','x2'),(O,None,'x2')).note('Strict > modelled as >=.').rec()
C(85).v('dresses',True,'how many dresses').v('suits',True,'suits to make each week').sense('maximize','I want to optimize my weekly production to maximize profits.').oc(N,N)\
 .lin('sewing machine hours',None,'<=').lin('embroidery machine hours',None,'<=').ask((R,'c1'),(R,'c2')).note('').rec()
C(86).v('acres of carrots',False,'carrots').v('acres of onions',False,'onions').sense('maximize','I want to grow enough carrots and onions to make the most profit possible.').oc(N,N)\
 .lin('land',[(1,'I have 120 acres of land.')]*2,'<=',120,'I have 120 acres of land.')\
 .lin('tractor days',None,'<=',120,'I have 120 days available for tractor use each year.')\
 .lin('hand-picking days',None,'<=',200,'I have 200 days available for hand-picking each year.')\
 .ask((O,None,'x1')).note('Rambling quantities/percentages not modelled.').rec()
C(87).v('Berry mix A bags',True,'Berry mix A').v('Berry mix B bags',True,'Berry mix B').sense('minimize','I want to minimize the cost of buying the berry mixes.')\
 .oc((15.5,'Berry mix A costs $15.50 per bag'),(0.75,'Berry mix B costs $0.75 per bag'))\
 .lin('blueberries',None,'>=',150,'at least 150 grams of blueberries').lin('blackberries',None,'>=',125,'125 grams of blackberries')\
 .ask((CC,'c1','x1'),(CC,'c2','x1'),(CC,'c1','x2'),(CC,'c2','x2')).note('Inconsistent "totaling $12" ignored.').rec()
C(88).v('keyboards',True,'keyboards').v('PC controllers',True,'PC controllers').oc((20,'The profit per keyboard sold is $20'),(10,'the profit per PC controller sold is $10'))\
 .lin('floor space',None,'<=',200,'we only have 200 sq ft of floor space available')\
 .ratio('controllers at least 35%','x2','>=',0.35,'at least 35% of our stock as PC controllers')\
 .lin('inventory capital',None,'<=',5000,'a maximum of $5,000 worth of capital tied up in inventory')\
 .ask((S,)).note('Sense only "optimize my profits"; agent asks to confirm maximize.').rec()
C(89).v('cheeseburgers',True,'cheeseburgers').v('fries',True,'fries').sense('maximize','I want to make the most money possible.').oc(N,N)\
 .lin('limitation (unspecified)',None,'<=').ask((R,'c1')).note('Placeholder for asked limits.').rec()
C(90).v('experiment alpha runs',True,'experiment alpha').v('experiment beta runs',True,'experiment beta').oc(N,N)\
 .lin('metal',[(3,'For experiment alpha, we need 3 units of metal'),(5,'for experiment beta, we need 5 units of metal')],'<=',850,'we have a total of 850 units of metal')\
 .lin('acid',[(5,'5 units of acid'),(4,'4 units of acid')],'<=')\
 .ask((O,None,'x1'),(O,None,'x2')).note('Sense not stated. Acid availability unclear ("75% of acid ... totaling 925"), left null.').rec()
C(91).v('pancakes',True,'pancake').v('waffles',True,'waffle').oc((5,'I make a profit of $5 per pancake'),(7,'$7 per waffle'))\
 .lin('flour',None,'<=',5000,'I have 5000 grams of flour').lin('butter',None,'<=',2000,'2000 grams of butter available')\
 .ask((CC,'c1','x1'),(CC,'c2','x1'),(CC,'c1','x2'),(CC,'c2','x2')).note('Sense not confirmed by user ("optimize my profit").').rec()
C(92).v('sleeper class tickets',True,'sleeper class tickets').v('regular tickets',True,'regular tickets').oc(N,N)\
 .ask((O,None,'x1')).note('Sense not confirmed by user ("optimize my profit").').rec()
C(93).v('small bowls',True,'how many small bowls').v('large bowls',True,'how many large bowls').sense('maximize','I want to make the most money from selling the bowls.')\
 .oc((5,'The profit per small bowl is $5'),(8,'the profit per large bowl is $8'))\
 .lin('kiwi',[(3,'The small bowl contains 3 units of kiwi'),(5,'The large bowl contains 5 units of kiwi')],'<=',100,'We have 100 units of kiwi')\
 .lin('mango',[(2,'2 units of mango'),(4,'4 units of mango')],'<=',120,'120 units of mango')\
 .lin('pineapple',[(5,'5 units of pineapple. The large'),(8,'8 units of pineapple.')],'<=',150,'150 units of pineapple available')\
 .ask((R,'c1'),(R,'c2'),(R,'c3')).note('Absurd earlier contents superseded. Question re-asks stated availabilities.').rec()
C(94).v('GPU investment',False,'GPUs').v('CPU investment',False,'CPUs').v('software investment',False,'software').v('mobile devices investment',False,'mobile devices')\
 .sense('maximize','I want to maximize my return on investment.').oc(N,N,N,N)\
 .mult('GPUs at most CPUs','x1','<=',1,"the amount I invest in GPUs can't be more than the amount I invest in CPUs",'x2')\
 .mult('mobile at most software','x4','<=',1,"the amount invested in mobile devices can't be more than the amount invested in software",'x3')\
 .ratio('GPUs at most 9%','x1','<=',0.09,'I can only invest at most 9% of my total investment in GPUs')\
 .ask((O,None,'x1'),(O,None,'x2'),(O,None,'x3'),(O,None,'x4')).note('Total budget not given.').rec()
C(95).v('bookcases',True,'how many bookcases').v('garden chairs',True,'how many garden chairs').oc(N,N)\
 .lin('woodworking hours',None,'<=').lin('boxes of nails',None,'<=').lin('units of varnish',None,'<=')\
 .ask().note('Sense not stated. Generic "any other information" question.').rec()
C(96).v('violins',True,'violins').v('harps',True,'harps').oc(N,N)\
 .lin('factory limitation (unspecified)',None,'<=').ask((R,'c1')).note('Sense not confirmed by user ("optimize my profits"). Placeholder.').rec()
C(97).v('Milk Money',False,'"Milk Money"').v('Cheese Money',False,'"Cheese Money"').sense('maximize','I want to maximize my earnings.').oc(N,N)\
 .lin('total investment',[(1,'I have a total of $30000 to invest.')]*2,'<=',30000,'I have a total of $30000 to invest.')\
 .bound('milk cap','x1','<=',25000,'invest at most $25000 in the milk industry')\
 .mult('milk at least three times cheese','x1','>=',3,'the money invested in the milk industry must be at least three times as much','x2')\
 .ask().note('Generic "any other information" question. Returns unknown.').rec()
C(98).v('regular truck trips',True,'regular trucks').v('refrigerated truck trips',True,'refrigerated trucks').oc((70,'Regular trucks can carry 70 packages per trip'),(100,'refrigerated trucks can carry 100 packages per trip'))\
 .lin('transport budget',[(50,'It costs $50 per trip for a regular truck'),(70,'$70 per trip for a refrigerated truck')],'<=',5000,'I have a budget of $5000 for truck transportation.')\
 .mult('refrigerated at most regular','x2','<=',1,"I don't use more refrigerated trucks than regular trucks",'x1')\
 .ask((S,)).note('Sense not stated ("optimize the number of potato packages"). Absurd inspection rule ignored.').rec()
C(99).v('milk chocolate pieces',True,'how many milk chocolate pieces').v('dark chocolate pieces',True,'how many dark chocolate pieces')\
 .oc((0.5,'each milk chocolate piece costs $0.50'),(0.75,'each dark chocolate piece costs $0.75'))\
 .lin('cacao',[(3,'Each milk chocolate piece has 3 units of cacao'),(4,'Each dark chocolate piece has 4 units of cacao')],'>=',120,'at least 120 units of cacao')\
 .lin('sugar',[(2,'2 units of sugar'),(1,'1 unit of sugar')],'>=',80,'80 units of sugar')\
 .ask((CC,'c1','x1'),(CC,'c2','x1')).note('Sense not confirmed by user ("optimize my chocolate mixture costs"). Absurd values superseded.').rec()
