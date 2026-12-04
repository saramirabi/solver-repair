from lib import *
O='objective_coefficient';CC='constraint_coefficient';R='constraint_rhs';RF='ratio_fraction';MF='multiple_factor';S='objective_sense'
N=(None,None);K='skip'
C(23).v('fish tacos',True,'how many fish tacos').v('chicken tacos',True,'how many chicken tacos').oc((6,'I make a profit of $6 per fish taco'),(4,'$4 per chicken taco'))\
 .bound('min fish','x1','>=',20,'I sell at least 20 fish tacos').bound('min chicken','x2','>=',40,'at least 40 chicken tacos each day')\
 .bound('max fish','x1','<=',50,"I also can't make more than 50 fish tacos").bound('max chicken','x2','<=',60,'or 60 chicken tacos')\
 .lin('taco shells',[(1,'I only have enough taco shells to make 80 tacos total')]*2,'<=',80,'I only have enough taco shells to make 80 tacos total')\
 .ask((R,'c5')).note('Sense not stated ("optimize my profit"). Question re-asks total capacity already given (80).').rec()
C(24).v('coffees',True,'the number of coffees').v('hot chocolates',True,'hot chocolates I sell').sense('maximize','My objective is to maximize my profit.').oc(N,N)\
 .lin('limitation (unspecified)',None,'<=').ask((R,'c1')).note('Placeholder for asked limitation.').rec()
C(25).v('personal licenses',True,'a personal license').v('commercial licenses',True,'a commercial license').oc(N,N)\
 .lin('production cost budget',None,'<=').ask((CC,'c1','x1'),(CC,'c1','x2')).note('Sense not stated ("optimize my profits"). Costs assumed to enter a budget constraint; placeholder c1.').rec()
C(26).v('goat curry bowls',True,'goat curry').v('chicken curry bowls',True,'chicken curry').sense('minimize','to use the least amount of curry base')\
 .oc((6,'Each bowl of goat curry needs 3 units of goat meat and 6 units of curry base'),(5,'5 units of curry base'))\
 .lin('goat meat',[(3,'Each bowl of goat curry needs 3 units of goat meat'),K],'<=',1500,'we have 1500 units of goat meat')\
 .lin('chicken meat',[K,(5,'Each bowl of chicken curry needs 5 units of chicken meat')],'<=',2000,'2000 units of chicken meat available')\
 .ratio('chicken at least 25%','x2','>=',0.25,'at least 25% of the bowls are chicken curry')\
 .mult('more goat than chicken','x1','>=',1,'we want to make more goat curry bowls than chicken curry bowls','x2')\
 .ask((O,None,'x1')).note('Question re-asks curry base per goat bowl (already stated: 6).').rec()
C(27).v('calcium pills',True,'how many calcium pills').v('vitamin D pills',True,'how many vitamin D pills').sense('minimize','minimize the time it takes for them to be effective')\
 .oc(N,(6,'Each vitamin D pill takes 6 minutes to be effective.'))\
 .lin('total pills',[(1,'I need to take at least 130 pills in total')]*2,'>=',130,'I need to take at least 130 pills in total')\
 .bound('min vitamin D','x2','>=',40,'at least 40 of those have to be vitamin D pills')\
 .mult('more calcium than vitamin D','x1','>=',1,'I need to take more calcium pills than vitamin D pills','x2')\
 .ask((O,None,'x1')).note('').rec()
C(28).v('regular desks',True,'how many regular desks').v('standing desks',True,'how many standing desks').sense('maximize','My main objective is to maximize the seating availability in our office.').oc(N,N)\
 .lin('budget',[(150,'Regular desks cost $150'),N],'<=',2500,'we have a limited budget of $2500 for buying desks')\
 .lin('floor space',None,'<=',250,'we have a maximum of 250 square feet of space available for desks')\
 .ask((CC,'c1','x2')).note('Seating per desk and space per desk unknown.').rec()
C(29).v('hardwood flooring units',None,'how many units of hardwood flooring').v('carpet units',None,'how many units of carpet').oc((400,'The profit per hardwood flooring is $400'),(650,'the profit per carpet is $650'))\
 .lin('cutting hours',None,'<=',200,'I only have 200 hours available for cutting')\
 .lin('installation hours',None,'<=',400,'400 hours available for installation')\
 .ask().note('Sense not stated ("optimize my profit"). Generic "any other information" question. Hours per unit unknown.').rec()
C(30).v('crabs',True,'crabs').v('lobsters',True,'lobsters').sense('maximize','I want to maximize profit.').oc(N,N)\
 .lin('cleaning time',None,'<=',400,'I have 400 minutes available for cleaning')\
 .lin('shelling time',None,'<=',900,'900 minutes available for shelling')\
 .ask((CC,'c1','x1'),(CC,'c2','x1'),(CC,'c1','x2'),(CC,'c2','x2')).note('').rec()
C(31).v('commercials with famous actors',True,'commercials with famous actors').v('commercials with regular people',True,'commercials with regular people').v('commercials with no people',True,'commercials with no people')\
 .sense('maximize','We want to maximize the viewership of our commercials.').oc(N,N,N)\
 .lin('commercial budget',None,'<=').ask((CC,'c1','x1'),(CC,'c1','x2'),(CC,'c1','x3')).note('Budget constraint introduced by agent; values unknown.').rec()
C(32).v('regular microphones',True,'a regular one').v('premium microphones',True,'a premium one').sense('maximize','I want to maximize my profit.')\
 .oc((80,'The regular microphone costs $75 and yields a profit of $80.'),(95,'The premium one costs $100 and yields a profit of $95.'))\
 .lin('inventory budget',[(75,'The regular microphone costs $75'),(100,'The premium one costs $100')],'<=',30000,'I have a budget of $30,000 for inventory')\
 .lin('monthly demand',[(1,'a maximum monthly demand of 300 microphones')]*2,'<=',300,'a maximum monthly demand of 300 microphones')\
 .lin('other limitation (unspecified)',None,'<=').ask((R,'c3')).note('Ignored implausible "100,000 microphones in reserve". Placeholder c3 for asked additional constraint.').rec()
C(33).v('steaks',True,'how many steaks').v('chicken breasts',True,'chicken breasts to eat each week').oc(N,N)\
 .bound('min steaks','x1','>=',10,'I need to eat at least 10 steaks')\
 .mult('chicken at least twice steaks','x2','>=',2,'at least twice as many chicken breasts as steaks','x1')\
 .lin('protein',None,'>=',1200,'I also need to consume at least 1200g of protein.')\
 .ask((O,None,'x1')).note('Sense not explicitly stated ("optimize my calorie intake"). Calories and protein per item unknown.').rec()
C(34).v('rings',True,'rings').v('necklaces',True,'necklaces').sense('maximize','I want to maximize my profit.').oc(N,N)\
 .lin('heating machine hours',None,'<=',15,'my heating machine is only available for 15 hours a day')\
 .lin('polishing machine hours',None,'<=',12,'my polishing machine is only available for 12 hours a day')\
 .ask((CC,'c1','x1'),(CC,'c2','x1'),(CC,'c1','x2'),(CC,'c2','x2')).note('Unclear "0.5 rings per hour" not modelled.').rec()
C(35).v('hoodies',True,'hoodies').v('sweaters',True,'sweaters').oc(N,N)\
 .lin('fabric',None,'<=').lin('dye',None,'<=').ask((R,'c1'),(R,'c2')).note('Sense not stated ("optimize my profit").').rec()
C(36).v('treatment pills',True,'treatment pills').v('prevention pills',True,'prevention pills').oc(N,N)\
 .lin('budget',None,'<=',10000,'we have a budget of 10,000 dollars')\
 .bound('min treatment pills','x1','>=',50,'We also need to buy at least 50 treatment pills.')\
 .mult('prevention at least twice treatment','x2','>=',2,'we need to order at least twice as many prevention pills as treatment pills','x1')\
 .ask((CC,'c1','x1'),(CC,'c1','x2')).note('Sense not stated ("optimize the number of patients we can treat").').rec()
C(37).v('Combo 1',True,'Combo 1').v('Combo 2',True,'Combo 2').oc((4,'The profit per combo 1 is $4'),(4.5,'the profit per combo 2 is $4.50'))\
 .lin('gummy bears',[(25,'Combo 1 contains 25 grams of gummy bears'),N],'<=')\
 .lin('gummy worms',[(20,'20 grams of gummy worms'),N],'<=')\
 .lin('sour candies',[(15,'15 grams of sour candies'),N],'<=')\
 .ask((R,'c1'),(R,'c2'),(R,'c3')).note('Sense not stated ("optimize my profit"). Combo 2 contents unknown.').rec()
C(38).v('energy drink R cans',True,'The energy drink R').v('other energy drink cans',True,'how many cans of each energy drink').oc((4,'The energy drink R costs $4'),N)\
 .lin('caffeine',None,'>=',30,'I need at least 30 units of caffeine').lin('water',None,'>=',50,'50 units of water')\
 .ask((O,None,'x2')).note('Sense not stated ("optimize the cost"). Second drink unnamed.').rec()
C(39).v('original combo meals',True,'the original').v('experimental combo meals',True,'the experimental').sense('minimize','We just want to minimize the total cooking time.').oc(N,N)\
 .lin('constraint (unspecified)',None,'<=').ask((R,'c1')).note('Placeholder for asked constraints.').rec()
C(40).v('coats',True,'coats').v('shirts',True,'shirts').oc((12,'I make a profit of $12 for each coat'),(8,'$8 for each shirt'))\
 .bound('max coats','x1','<=',100,'the most coats I could sell in a month would be 100')\
 .mult('shirts at most four times coats','x2','<=',4,'the most shirts I could sell is four times the number of coats I sell','x1')\
 .lin('spending',[(55,'A coat costs me $55'),(25,'a shirt costs me $25')],'<=',50000,'I can only spend at most $50,000 on coats and shirts.')\
 .bound('min shirts','x2','>=').ask((R,'c4')).note('Sense not stated. Implausible "minimum of 100 million coats" omitted (contradicts max 100).').rec()
C(41).ask().note('No dialogue yet; greeting question only.').rec()
C(42).v('Fertilizer A (kg)',False,'Fertilizer A').v('Fertilizer B (kg)',False,'Fertilizer B').sense('minimize','I want to minimize the amount of vitamin D in the plant nutrition.')\
 .oc((5,'5 units of vitamin D in each kilogram'),(9,'9 units of vitamin D in each kilogram'))\
 .lin('nitrogen',[(13,'Fertilizer A contains 13 units of nitrogen'),(8,'Fertilizer B contains 8 units of nitrogen')],'>=',220,'at least 220 units of nitrogen')\
 .lin('phosphoric acid',[(5,'5 units of phosphoric acid'),(14,'14 units of phosphoric acid')],'>=',160,'at least 160 units of phosphoric acid')\
 .lin('vitamin A',[(6,'6 units of vitamin A and 5 units of vitamin D'),(6,'6 units of vitamin A and 9 units of vitamin D')],'<=',350,"can't have more than 350 units of vitamin A")\
 .lin('additional rule (unspecified)',None,'<=').ask((R,'c4')).note('Incoherent cost percentages ignored. Placeholder c4 for asked rules.').rec()
C(43).v('drones',True,'the number of drones').v('couriers',True,'couriers I use').sense('minimize','I want to minimize the total number of deliveries using drones.').oc(N,K)\
 .lin('deliveries per hour',None,'>=',800,'I need to deliver at least 800 packages every hour')\
 .lin('hourly cost',None,'<=',1300,"I can't spend more than $1300 per hour on delivery")\
 .mult('drones at most couriers','x1','<=',1,"the number of drones can't be more than the number of couriers",'x2')\
 .ask((CC,'c2','x1'),(CC,'c2','x2')).note('Objective counts drone deliveries only; per-drone delivery rate unknown.').rec()
C(44).v('skirts',True,'skirts').v('coats',True,'coats').sense('maximize','I want to optimize my weekly production to maximize profit.').oc(N,N)\
 .lin('sewing machine hours',[(3,'A skirt takes 3 hours on the sewing machine'),(2,'A coat takes 2 hours on the sewing machine')],'<=',25,'We have 25 hours available on the sewing machine')\
 .lin('embroidery machine hours',[(5,'5 hours on the embroidery machine'),(3.5,'3.5 hours on the embroidery machine')],'<=',35,'35 hours available on the embroidery machine each week')\
 .ask((O,None,'x1'),(O,None,'x2')).note('').rec()
C(45).v('Mixture A',False,'Mixture A').v('Mixture B',False,'Mixture B').sense('maximize','We want to maximize the total amount of eruption produced.')\
 .oc((2,'Mixture A produces 2 units of eruption per unit of mixture used.'),(4,'Mixture B produces 4 units of eruption per unit of mixture used.'))\
 .lin('baking soda',[(3,'You need 3 units of baking soda for every unit of Mixture A.'),(4,'Every unit of Mixture B requires 4 units of baking soda.')],'<=',200,'We have 200 units of baking soda')\
 .lin('vinegar',[(5,'Mixture A uses 5 units of vinegar.'),N],'<=',300,'300 units of vinegar')\
 .lin('garbage',None,'<=',60,'We can generate at most 60 units of garbage.')\
 .ask((CC,'c2','x2')).note('Garbage per unit mixture unknown.').rec()
C(46).v('standing tables',True,'standing tables').v('dining tables',True,'dining tables').oc(N,N)\
 .lin('parts production hours',[(2,'It takes 2 hours to produce the parts'),(4,'It takes 4 hours to produce the parts')],'<=')\
 .lin('assembly hours',[(2.5,'2.5 hours to assemble'),(1,'1 hour to assemble')],'<=')\
 .lin('polishing hours',[(2,'and 2 hours to polish'),(1.5,'1.5 hours to polish a dining table')],'<=')\
 .ask((R,'c1'),(R,'c2'),(R,'c3')).note('Sense not stated ("optimize my monthly profit").').rec()
C(47).v('phones',True,'how many phones').v('laptops',True,'how many laptops').sense('maximize','to maximize my profit').oc((120,'I make a profit of $120 on each phone'),(40,'$40 on each laptop'))\
 .lin('floor space',None,'<=',400,'I have a total of 400 square feet of floor space available for phones and laptops.')\
 .lin('budget',[(400,'Each phone costs $400'),(100,'each laptop costs $100')],'<=',6000,'My total budget is $6,000.')\
 .ratio('laptops at least 80%','x2','>=',0.8,'I also need to keep at least 80% laptops compared to total stock')\
 .ask((CC,'c1','x1'),(CC,'c1','x2')).note('').rec()
C(48).v('area cut by heavy-duty yard machine (sq ft)',False,'how many square feet the heavy-duty yard machine should cut').v('area cut by gas lawn mower (sq ft)',False,'how many square feet the gas lawn mower should cut')\
 .sense('minimize','I want to minimize the total time it takes to cut the grass.').oc(N,N)\
 .lin('machine usage limit (unspecified)',None,'<=').ask((R,'c1')).note('Placeholder for asked limits.').rec()
C(49).v('blue jelly pouches',True,'blue and red jelly pouches').v('red jelly pouches',True,'blue and red jelly pouches').sense('minimize','to minimize their costs').oc(N,N)\
 .lin('calcium',None,'>=',30,'at least 30 units of calcium').lin('potassium',None,'>=',25,'25 units of potassium').lin('sodium',None,'>=',30,'30 units of sodium')\
 .ask((O,None,'x1'),(O,None,'x2')).note('Pouch colours named by agent only.').rec()
C(50).v('donuts',True,'how many donuts').v('pastries',True,'pastries to make').oc((2,'The profit per donut is $2.'),(4,'I make a profit of $2 per donut and $4 per pastry.'))\
 .lin('baking machine minutes',[(2,'Each donut takes 2 minutes on the baking machine'),(5,'Each pastry takes 5 minutes on the baking machine')],'<=',10000,'The baking machine can only be used for 10,000 minutes')\
 .lin('stuffing machine minutes',[(3,'3 minutes on the stuffing machine'),(2,'2 minutes on the stuffing machine')],'<=',7000,'the stuffing machine can only be used for 7,000 minutes')\
 .ask((O,None,'x2')).note('Sense not stated ("optimize my profit"). Question re-asks pastry profit already stated ($4). Absurd negative times ignored.').rec()
