from lib import *
O='objective_coefficient';CC='constraint_coefficient';R='constraint_rhs';RF='ratio_fraction';MF='multiple_factor';S='objective_sense'
N=(None,None)
C(0).v('regular packages',True,'how many regular packages').v('premium packages',True,'how many premium packages').sense('maximize','optimize how many regular and premium packages I make to treat the most people').oc(N,N)\
 .lin('resource/production capacity limit (unspecified)',None,'<=').ask((R,'c1')).note('Objective: people treated; per-package values unknown. Agent asks about resource/capacity limits; placeholder constraint added.').rec()
C(1).v('regular liquid supplement',None,'regular').v('premium liquid supplement',None,'premium').sense('minimize','I want to minimize the total cost of the supplements I use.').oc(N,N)\
 .lin('minimum iron requirement',None,'>=',30,'I need a minimum of 30 grams of iron.').ask().note('Generic "any additional information" question; no specific slot asked. Iron content per unit and costs unknown.').rec()
C(2).v('stuffed beavers',True,'stuffed beavers').v('stuffed bears',True,'stuffed bears').sense('maximize','maximize those profits').oc(N,N)\
 .lin('production time',None,'<=',2000,'we only have 2000 minutes available to make both stuffed animals')\
 .mult('beavers at least three times bears','x1','>=',3,'We have to make at least three times as many beavers as bears','x2')\
 .ask((O,None,'x1'),(O,None,'x2')).note('Minutes per toy unknown.').rec()
C(3).v('bear plush toys',True,'the number of bear plush toys').v('dog plush toys',True,'the number of dog plush toys').sense('maximize','maximize my profit').oc((4,'I make a profit of $4 for each bear'),(5,'$5 for each dog plush toy'))\
 .lin('production time',None,'<=',1000,'I only have 1000 minutes available to make both types of toys')\
 .mult('bears at least two times dogs','x1','>=',2,'I need to make at least two times as many bears as dogs','x2')\
 .ask((CC,'c1','x1'),(CC,'c1','x2')).note('').rec()
C(4).v('space for sunflowers (sq ft)',False,'how much space to allocate for sunflowers').v('space for roses (sq ft)',False,'how much space to allocate for roses').oc(N,N)\
 .lin('field area',[(1,'I only have 100 square feet of field to work with')]*2,'<=',100,'I only have 100 square feet of field to work with')\
 .lin('seed budget',None,'<=',6500,'I only have $6500 to spend on seeds')\
 .ask((CC,'c2','x1'),(CC,'c2','x2')).note('Sense not stated (only "optimize my profit"). Seed cost per unit area unknown.').rec()
C(5).v('investment in wood industry',False,'wood').v('investment in bamboo industry',False,'bamboo industries').sense('maximize','I want to maximize my average return on my investments.').oc(N,N)\
 .lin('total investment',[(1,'I have $10,000 to invest.')]*2,'<=',10000,'I have $10,000 to invest.')\
 .mult('wood at least four times bamboo','x1','>=',4,'invest at least four times as much in the wood industry as in the bamboo industry','x2')\
 .bound('wood investment cap','x1','<=',7000,"I can't invest more than $7000 in the wood industry")\
 .ask((O,None,'x1'),(O,None,'x2')).note('Returns per industry unknown.').rec()
C(6).v('daisy bouquets',True,'how many bouquets of daisies').v('lily bouquets',True,'how many bouquets of lilies').oc((5,'Each bouquet of daisies earns me $5 in profit'),(4,'lilies are $4 each'))\
 .lin('clipping time',[(3,'It takes 3 minutes to clip a bouquet of daisies.'),N],'<=',1000,'I have 1000 minutes available for clipping')\
 .lin('packaging time',None,'<=',650,'650 minutes for packaging each day')\
 .bound('daisy contract minimum','x1','>=',25,'at least 25 bouquets of daisies to a local restaurant')\
 .ask((CC,'c2','x1')).note('Lily clipping time and packaging times unknown.').rec()
C(7).v('gamma experiments',True,'the gamma experiment').v('omega experiments',True,'the omega experiment').sense('maximize','I want to maximize the total amount of element A produced.').oc(N,N)\
 .lin('limiting resource (unspecified)',None,'<=').ask((R,'c1')).note('Agent asks for limiting factors; placeholder constraint. Integrality assumed for experiment counts.').rec()
C(8).v('cheap boxes',True,'cheap').v('expensive boxes',True,'expensive').sense('maximize','I want to maximize the amount of foam produced.').oc(N,N)\
 .lin('metal availability',[(3,'for the cheap box, we need 3 units of metal'),(5,'For the expensive box, we need 5 units of metal')],'<=')\
 .lin('acid availability',[(5,'5 units of acid'),(8,'8 units of acid')],'<=')\
 .ask((R,'c1'),(R,'c2')).note('Foam per box unknown.').rec()
C(9).v('wine (liters)',False,'wine').v('kombucha (liters)',False,'kombucha').oc(N,N)\
 .lin('water availability',None,'<=',7000,'We have 7000 units of water')\
 .lin('tea availability',None,'<=',9000,'9000 units of tea available')\
 .mult('more wine than kombucha','x1','>=',1,'we produce more wine than kombucha','x2')\
 .ratio('kombucha at least 20%','x2','>=',0.2,'at least 20% of what we produce is kombucha')\
 .ask((O,None,'x1')).note('Sense not explicitly stated (user said "optimize the amount of fruit"). Objective coefficients = fruit per liter.').rec()
C(10).v('Egret paint (liters)',False,'Egret').v('Crane paint (liters)',False,'Crane').sense('minimize','I want to minimize the cost of the paint').oc((0.4,'Egret paint costs $0.40 per liter'),(1.2,'Crane paint costs $1.20 per liter'))\
 .lin('mixture quality rating',[(60,'The Egret paint has a quality rating of 60'),(85,'the Crane paint has a quality rating of 85')],'>=',70,'I need a quality rating of at least 70 for the paint mixture.')\
 .ask((CC,'c1','x1'),(CC,'c1','x2')).note('Quality is a blend average; modelled as weighted sum >= 70 (implicitly per liter of mix).').rec()
C(11).v('helicopter trips',True,'helicopter').v('bus trips',True,'bus').oc((1,'A helicopter trip takes 1 hour.'),(3,'The bus trip takes 3 hours.'))\
 .lin('patients transported',[(5,'A helicopter can transport 5 patients per trip'),(8,'a bus can transport 8 patients per trip')],'>=',120,'We need to transport at least 120 patients.')\
 .lin('additional limitation (unspecified)',None,'<=').ask((R,'c2')).note('Sense not explicitly stated ("optimize the total time"). Agent asks for other constraints; placeholder c2.').rec()
C(12).v('multiple choice questions',True,'how many multiple choice questions').v('short answer questions',True,'how many short answer questions').oc(N,N)\
 .lin('total questions',[(1,'I can answer at most 30 questions in total.')]*2,'<=',30,'I can answer at most 30 questions in total.')\
 .bound('min MC','x1','>=',15,'at least 15 multiple choice questions').bound('min SA','x2','>=',10,'at least 10 short answer questions')\
 .bound('max MC','x1','<=',20,'I can answer at most 20 multiple choice questions').bound('max SA','x2','<=',20,'20 short answer questions')\
 .ask((O,None,'x1'),(O,None,'x2')).note('').rec()
C(13).v('display shelves',True,'display shelves').v('plant stands',True,'plant stands').sense('maximize','My goal is to maximize my profit.').oc(N,N)\
 .lin('resource availability (unspecified)',None,'<=').ask((R,'c1')).note('Agent asks about resources; placeholder constraint.').rec()
C(14).ask((O,None,None)).note('Sense not stated ("optimize our monthly profit"). No products named yet; agent asks lipstick types and profit per type.').rec()
C(15).v('investment in fertilizer company',False,'fertilizer').v('investment in pesticide company',False,'pesticide companies').sense('maximize','maximize my profit').oc(N,N)\
 .lin('investment limit (unspecified)',None,'<=').ask((R,'c1')).note('Agent asks for investment limits; placeholder constraint.').rec()
C(16).v('platinum necklaces',True,'platinum').v('silver necklaces',True,'silver necklaces').oc(N,N)\
 .lin('design hours',[(4,'A platinum necklace takes 4 hours to design'),(7,'A silver necklace takes 7 hours to design')],'<=')\
 .lin('crafting hours',[(15,'15 hours to craft'),(5,'5 hours to craft')],'<=')\
 .ask((R,'c1'),(R,'c2')).note('').rec()
C(17).v('refrigerators',True,'refrigerators').v('stoves',True,'stoves').sense('maximize','I want to maximize the overall profit made from selling refrigerators and stoves.').oc(N,N)\
 .lin('resource limit (unspecified)',None,'<=').ask((R,'c1')).note('Agent asks about limitations; placeholder constraint.').rec()
C(18).lin('dietary requirement (unspecified)',[],'>=').ask((R,'c1')).note('Sense not stated ("optimize my daily cost"). No food options identified yet; placeholder requirement constraint.').rec()
C(19).v('sunflowers',None,'sunflowers').v('roses',None,'roses').oc(N,N)\
 .lin('limitation (unspecified)',None,'<=').ask((R,'c1')).note('Sense not stated ("optimize my profit"). Placeholder constraint for asked limitations.').rec()
C(20).v('shuttlecocks',True,'shuttlecocks').v('volleyballs',True,'volleyballs').sense('maximize','We want to maximize our profit.').oc(N,N)\
 .lin('resource limit (unspecified)',None,'<=').ask((R,'c1')).note('Placeholder constraint for asked limitations.').rec()
C(21).v('foldable cellphones',True,'foldable cellphones').v('regular cellphones',True,'regular cellphones').sense('maximize',"I'm trying to maximize my profit.").oc(N,N)\
 .lin('hardware hours',None,'<=',200,'The hardware section only has 200 hours available per week')\
 .lin('software hours',None,'<=',150,'the software section only has 150 hours available per week')\
 .ask((O,None,'x1'),(O,None,'x2')).note('Hours per phone not provided.').rec()
C(22).v('mountain bikes',True,'mountain bikes').v('road bikes',True,'road bikes').oc(N,N)\
 .lin('monthly sales',[(1,"I can't sell more than 150 bikes in a month")]*2,'<=',150,"I can't sell more than 150 bikes in a month")\
 .lin('inventory value',[(750,'A mountain bike costs $750'),(1000,'a road bike costs $1000')],'<=',40000,"I don't want to have more than $40,000 worth of bikes in stock")\
 .ask((O,None,'x1'),(O,None,'x2')).note('Ignored contradictory "50%/50% totals 130%" statement.').rec()
